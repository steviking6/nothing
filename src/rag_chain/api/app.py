"""Application FastAPI du RAG.

Lancement :
    uvicorn rag_chain.api.app:app --host 0.0.0.0 --port 8000

L'index est construit en mémoire au démarrage du serveur (PDF de `RAG_PDF_DIR`, `data/raw` par défaut) :
le serveur ne répond qu'une fois l'index prêt, et ne démarre pas si la construction échoue.

`RAG_API_KEYS` est obligatoire : sans clé, le serveur ne démarre pas (voir `rag_chain.api.security`).
"""

import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from rag_chain.api.routes.ask import router
from rag_chain.api.security import RateLimiter, SecuritySettings, security_from_env
from rag_chain.generation import RAGChain, generation_llm
from rag_chain.retrieval import build_retriever

logger = logging.getLogger(__name__)

DEFAULT_PDF_DIR = "data/raw"


def default_chain() -> RAGChain:
    """Chaîne avec les réglages par défaut. Clés lues dans l'environnement (ou `.env` en local)."""
    from dotenv import load_dotenv

    load_dotenv()
    pdf_dir = os.environ.get("RAG_PDF_DIR", DEFAULT_PDF_DIR)
    logger.info("Construction de l'index depuis %s", pdf_dir)
    return RAGChain(retriever=build_retriever(pdf_dir), llm=generation_llm())


def create_app(
    chain_factory: Callable[[], Any] = default_chain,
    security_factory: Callable[[], SecuritySettings] | None = None,
) -> FastAPI:
    """Les deux fabriques sont appelées une fois, au démarrage ; les tests passent une chaîne factice.

    Sans `security_factory`, `/ask` est ouvert à tous : à réserver aux tests.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # La sécurité d'abord : une clé oubliée doit se voir avant de payer la construction de l'index.
        security = security_factory() if security_factory else None
        app.state.security = security
        app.state.limiter = RateLimiter(security) if security else None
        app.state.chain = chain_factory()
        yield
        app.state.chain = None

    app = FastAPI(title="RAG Chain", description="Questions sur les cours, réponses sourcées.", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app(security_factory=security_from_env)
