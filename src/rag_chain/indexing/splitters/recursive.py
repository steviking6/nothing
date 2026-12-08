"""Découpage retenu dans le notebook 03 : `recursive_1500_200`.

Sur nos cours (diapos de 300 à 900 caractères), il garde presque toujours une diapo
par chunk, et ne coupe que les pages longues.
"""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_chain.config import DEFAULT_INDEXING_SETTINGS

# Interface commune des stratégies de découpage (celle du notebook 03).
Splitter = Callable[[list[Document]], list[Document]]


def recursive_splitter(
    chunk_size: int = DEFAULT_INDEXING_SETTINGS.chunk_size,
    chunk_overlap: int = DEFAULT_INDEXING_SETTINGS.chunk_overlap,
) -> Splitter:
    """Découpe chaque page séparément : un chunk ne chevauche jamais deux pages.

    Les métadonnées de la page (`source`, `page`) sont copiées sur chacun de ses chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être strictement positif")
    if not 0 <= chunk_overlap < chunk_size:
        # LangChain accepte overlap == chunk_size, ce qui n'a pas de sens.
        raise ValueError("chunk_overlap doit être compris entre 0 et chunk_size (exclu)")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def split(pages: list[Document]) -> list[Document]:
        return [c for c in splitter.split_documents(pages) if c.page_content.strip()]

    return split
