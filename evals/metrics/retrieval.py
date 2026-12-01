"""Métriques de retrieval déterministes (sans LLM juge).

La vérité terrain est exprimée en (source, page) plutôt qu'en identifiants de
chunks : les chunks changent à chaque fois qu'on modifie le splitter, alors que
les pages d'un PDF restent stables. On peut donc comparer deux stratégies de
chunking sur le même jeu de questions.
"""

from langchain_core.documents import Document


def is_relevant(doc: Document, source: str, pages: list[int]) -> bool:
    """Un chunk est pertinent s'il provient du bon PDF et d'une page attendue.

    PyPDFLoader renseigne `metadata["source"]` (chemin du fichier) et
    `metadata["page"]` (index de page, **à partir de 0**).
    """
    # TODO(human)
    raise NotImplementedError


def hit_at_k(retrieved: list[Document], source: str, pages: list[int], k: int) -> float:
    """1.0 si au moins un des k premiers chunks est pertinent, sinon 0.0."""
    return float(any(is_relevant(d, source, pages) for d in retrieved[:k]))


def reciprocal_rank(retrieved: list[Document], source: str, pages: list[int]) -> float:
    """1 / rang du premier chunk pertinent (0.0 si aucun)."""
    for rank, doc in enumerate(retrieved, start=1):
        if is_relevant(doc, source, pages):
            return 1.0 / rank
    return 0.0
