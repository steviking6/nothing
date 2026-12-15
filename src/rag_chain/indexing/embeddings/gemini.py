"""Embeddings retenus dans le notebook 03 : `gemini-embedding-001`.

Pas de contrôle de quota ici : il sera fait par utilisateur, côté API/agent.
`GoogleGenerativeAIEmbeddings` découpe déjà les documents en lots de 100 (maximum de l'API).
"""

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_chain.config import DEFAULT_INDEXING_SETTINGS, IndexingSettings


def gemini_embeddings(settings: IndexingSettings = DEFAULT_INDEXING_SETTINGS) -> GoogleGenerativeAIEmbeddings:
    """Embeddings Gemini. La clé est lue dans GOOGLE_API_KEY (ou GEMINI_API_KEY)."""
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
