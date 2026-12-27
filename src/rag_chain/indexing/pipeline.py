"""Pipeline d'indexation : PDF → pages → chunks → vecteurs → index."""

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from rag_chain.config import DEFAULT_INDEXING_SETTINGS, IndexingSettings
from rag_chain.indexing.embeddings import gemini_embeddings
from rag_chain.indexing.loaders import load_pdfs
from rag_chain.indexing.splitters import recursive_splitter
from rag_chain.indexing.vectorstores import build_vectorstore

logger = logging.getLogger(__name__)


def build_chunks(
    pdf_dir: str | Path,
    *,
    settings: IndexingSettings = DEFAULT_INDEXING_SETTINGS,
) -> list[Document]:
    """Charge et découpe les PDF de `pdf_dir`, sans embeddings (BM25 en a besoin tels quels)."""
    pages = load_pdfs(
        pdf_dir,
        glob=settings.pdf_glob,
        drop_overlay_steps=settings.drop_overlay_steps,
        overlay_coverage=settings.overlay_coverage,
        excluded_pages=settings.excluded_pages,
    )
    if not pages:
        raise ValueError(f"Aucun PDF trouvé dans {pdf_dir} (motif {settings.pdf_glob!r})")

    chunks = recursive_splitter(settings.chunk_size, settings.chunk_overlap)(pages)
    logger.info("%d pages -> %d chunks", len(pages), len(chunks))
    return chunks


def build_index(
    pdf_dir: str | Path,
    *,
    embeddings: Embeddings | None = None,
    settings: IndexingSettings = DEFAULT_INDEXING_SETTINGS,
) -> InMemoryVectorStore:
    """Indexe tous les PDF de `pdf_dir`.

    Args:
        pdf_dir: dossier des PDF (sous-dossiers compris).
        embeddings: modèle d'embeddings ; par défaut Gemini (`settings.embedding_model`).
            Les tests passent un modèle factice.
        settings: réglages de chargement, de découpage et d'embeddings.
    """
    chunks = build_chunks(pdf_dir, settings=settings)
    return build_vectorstore(chunks, embeddings if embeddings is not None else gemini_embeddings(settings))
