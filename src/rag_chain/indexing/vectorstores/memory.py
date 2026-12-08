"""Index vectoriel en mémoire (celui des notebooks).

Rien n'est persisté : l'index est reconstruit à chaque lancement. Le choix d'une base
persistante (Chroma, etc.) viendra avec le déploiement.
"""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore


def build_vectorstore(chunks: list[Document], embeddings: Embeddings) -> InMemoryVectorStore:
    """Embedde les chunks et les indexe. Un index vide est refusé : c'est un bug en amont."""
    if not chunks:
        raise ValueError("Aucun chunk à indexer")
    return InMemoryVectorStore.from_documents(chunks, embeddings)
