"""Point d'entrée : des PDF au retriever, selon `RetrievalSettings`."""

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI

from rag_chain.config import (
    DEFAULT_INDEXING_SETTINGS,
    DEFAULT_RETRIEVAL_SETTINGS,
    IndexingSettings,
    RetrievalSettings,
)
from rag_chain.indexing import build_chunks
from rag_chain.indexing.embeddings import gemini_embeddings
from rag_chain.indexing.vectorstores import build_vectorstore
from rag_chain.retrieval.dense import dense_retriever
from rag_chain.retrieval.hybrid import hybrid_retriever
from rag_chain.retrieval.translation import TranslatingRetriever, detect_kb_language


def translation_llm(settings: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS) -> ChatGoogleGenerativeAI:
    """LLM de détection de langue et de traduction. La clé est lue dans GOOGLE_API_KEY."""
    return ChatGoogleGenerativeAI(model=settings.llm_model)


def build_retriever(
    pdf_dir: str | Path,
    *,
    embeddings: Embeddings | None = None,
    llm: Any = None,
    indexing: IndexingSettings = DEFAULT_INDEXING_SETTINGS,
    retrieval: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS,
) -> BaseRetriever:
    """Indexe les PDF de `pdf_dir` et renvoie le retriever.

    - Dense par défaut, hybride sur demande (l'index BM25 n'est construit que pour l'hybride).
    - Sur demande (`translate_question`), la question est traduite dans la langue des documents, détectée ici
      une seule fois.

    Args:
        embeddings: modèle d'embeddings ; par défaut Gemini. Les tests passent un modèle factice.
        llm: modèle de chat pour la détection de langue et la traduction ; par défaut `translation_llm`.
    """
    chunks = build_chunks(pdf_dir, settings=indexing)
    store = build_vectorstore(chunks, embeddings if embeddings is not None else gemini_embeddings(indexing))
    if retrieval.method == "hybrid":
        retriever: BaseRetriever = hybrid_retriever(store, chunks, retrieval)
    else:
        retriever = dense_retriever(store, retrieval)

    if not retrieval.translate_question:
        return retriever
    llm = llm if llm is not None else translation_llm(retrieval)
    language = retrieval.kb_language or detect_kb_language(chunks, llm)
    return TranslatingRetriever(retriever=retriever, language=language, llm=llm)
