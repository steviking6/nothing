"""Chaîne RAG complète : retrieval puis génération sourcée."""

from dataclasses import dataclass
from typing import Any

from langchain_core.retrievers import BaseRetriever

from rag_chain.config import DEFAULT_GENERATION_SETTINGS, GenerationSettings
from rag_chain.generation.answer import Answer, generate_answer


@dataclass
class RAGChain:
    """`retriever` peut traduire la question pour chercher ; la génération reçoit la question d'origine,
    pour répondre dans la langue de l'utilisateur."""

    retriever: BaseRetriever
    llm: Any
    settings: GenerationSettings = DEFAULT_GENERATION_SETTINGS

    def invoke(self, question: str) -> Answer:
        docs = self.retriever.invoke(question)
        return generate_answer(question, docs, self.llm, self.settings)
