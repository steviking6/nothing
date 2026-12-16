"""Retriever hybride : dense + BM25, fusionnés par RRF.

Pas le retriever par défaut : sur notre corpus, il fait moins bien que le dense seul (notebook 04).
Gardé pour les corpus où les questions emploient le vocabulaire exact des documents.
"""

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS, RetrievalSettings
from rag_chain.retrieval.bm25 import BM25Search
from rag_chain.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever(BaseRetriever):
    """Interroge l'index dense et BM25 (`settings.candidates` chunks chacun), puis garde les
    `settings.k` meilleurs après fusion. Les chunks gardent `source` et `page` pour les citations.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectorstore: Any   # tout objet avec `similarity_search(query, k)` (VectorStore LangChain)
    bm25: BM25Search
    settings: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        s = self.settings
        dense = self.vectorstore.similarity_search(query, k=s.candidates) if s.dense_weight else []
        lexical = self.bm25.search(query, k=s.candidates) if s.bm25_weight else []
        fused = reciprocal_rank_fusion(
            [dense, lexical], weights=[s.dense_weight, s.bm25_weight], rrf_constant=s.rrf_constant
        )
        return fused[: s.k]


def hybrid_retriever(
    vectorstore: Any,
    chunks: list[Document],
    settings: RetrievalSettings = DEFAULT_RETRIEVAL_SETTINGS,
) -> HybridRetriever:
    """`chunks` doit être exactement ce qui a été indexé dans `vectorstore`."""
    return HybridRetriever(vectorstore=vectorstore, bm25=BM25Search(chunks), settings=settings)

