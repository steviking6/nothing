"""Application FastAPI du RAG.

Lancement :
    uvicorn rag_chain.api.app:app --host 0.0.0.0 --port 8000

L'index est construit en mémoire au démarrage du serveur (PDF de `RAG_PDF_DIR`, `data/raw` par défaut) :
le serveur ne répond qu'une fois l'index prêt, et ne démarre pas si la construction échoue.

Chaque client peut aussi importer ses PDF (`/documents`). Ils sont gardés dans `RAG_LIBRARY_DIR` : ce dossier doit
survivre aux redémarrages.

`RAG_API_KEYS` est obligatoire : sans clé, le serveur ne démarre pas (voir `rag_chain.api.security`).
"""

import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

from fastapi import FastAPI

from rag_chain.api.routes import documents
from rag_chain.api.routes.ask import router
from rag_chain.api.security import RateLimiter, SecuritySettings, security_from_env
from rag_chain.config import DEFAULT_LIBRARY_SETTINGS
from rag_chain.generation import RAGChain, generation_llm
from rag_chain.indexing.embeddings import gemini_embeddings
from rag_chain.indexing.visuals import visual_llm
from rag_chain.library import Library
from rag_chain.retrieval import build_retriever

logger = logging.getLogger(__name__)

DEFAULT_PDF_DIR = "data/raw"
DEFAULT_LIBRARY_DIR = "data/library"


def default_chain() -> RAGChain:
    """Chaîne avec les réglages par défaut. Clés lues dans l'environnement (ou `.env` en local)."""
    from dotenv import load_dotenv

    load_dotenv()
    pdf_dir = os.environ.get("RAG_PDF_DIR", DEFAULT_PDF_DIR)
    logger.info("Construction de l'index depuis %s", pdf_dir)
    return RAGChain(retriever=build_retriever(pdf_dir), llm=generation_llm())


def default_library() -> Library:
    """Bibliothèque des PDF importés, avec les modèles Gemini par défaut."""
    from dotenv import load_dotenv

    load_dotenv()
    per_day = int(os.environ.get("RAG_VISUAL_PAGES_PER_DAY") or DEFAULT_LIBRARY_SETTINGS.visual_pages_per_day)
    return Library(
        os.environ.get("RAG_LIBRARY_DIR") or DEFAULT_LIBRARY_DIR,
        embeddings=gemini_embeddings(),
        llm=visual_llm(),
        answer_llm=generation_llm(),
        settings=replace(DEFAULT_LIBRARY_SETTINGS, visual_pages_per_day=per_day),
    )


def create_app(
    chain_factory: Callable[[], Any] = default_chain,
    security_factory: Callable[[], SecuritySettings] | None = None,
    library_factory: Callable[[], Library] | None = None,
) -> FastAPI:
    """Les fabriques sont appelées une fois, au démarrage ; les tests passent des objets factices.

    Sans `security_factory`, l'API est ouverte à tous : à réserver aux tests.
    Sans `library_factory`, l'import de PDF n'est pas proposé.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # La sécurité d'abord : une clé oubliée doit se voir avant de payer la construction de l'index.
        security = security_factory() if security_factory else None
        app.state.security = security
        app.state.limiter = RateLimiter(security) if security else None
        app.state.library = library_factory() if library_factory else None
        try:
            app.state.chain = chain_factory()
            yield
        finally:
            app.state.chain = None
            if app.state.library:
                app.state.library.close()

    app = FastAPI(title="RAG Chain", description="Questions sur les cours, réponses sourcées.", lifespan=lifespan)
    app.include_router(router)
    if library_factory:
        app.include_router(documents.router)
    return app


app = create_app(security_factory=security_from_env, library_factory=default_library)
