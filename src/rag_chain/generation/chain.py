"""Chaîne RAG complète : retrieval puis génération sourcée."""

from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.config import DEFAULT_GENERATION_SETTINGS, GenerationSettings
from rag_chain.generation.answer import Answer, PageImages, generate_answer


@dataclass(frozen=True)
class RAGResult:
    """La réponse et les chunks retrouvés (dans l'ordre du retrieval), pour évaluer les deux étapes."""

    answer: Answer
    docs: list[Document]


@dataclass
class RAGChain:
    """`retriever` peut traduire la question pour chercher ; la génération reçoit la question d'origine,
    pour répondre dans la langue de l'utilisateur."""

    retriever: BaseRetriever
    llm: Any
    settings: GenerationSettings = DEFAULT_GENERATION_SETTINGS
    images: PageImages | None = None   # image des pages à tableau, à figure ou scannées

    def run(self, question: str) -> RAGResult:
        docs = self.retriever.invoke(question)
        return RAGResult(answer=generate_answer(question, docs, self.llm, self.settings, self.images), docs=docs)

    def invoke(self, question: str) -> Answer:
        return self.run(question).answer
