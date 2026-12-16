"""Retriever retenu dans le notebook 04 : dense (similarité cosinus, top-k)."""

from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS, RetrievalSettings


def dense_retriever(
    vectorstore: VectorStore,
    settings: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS,
) -> VectorStoreRetriever:
    """Les `settings.k` chunks les plus proches de la question. Ils gardent `source` et `page`."""
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": settings.k})
