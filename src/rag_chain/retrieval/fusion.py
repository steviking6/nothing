"""Reciprocal Rank Fusion (Cormack et al., 2009).

Chaque chunk reçoit, pour chaque classement où il apparaît, `poids / (constante + rang)`.
On fusionne des **rangs**, pas des scores : les scores BM25 et cosinus ne sont pas sur la même
échelle, et les normaliser dépendrait de chaque question.
"""

from collections.abc import Sequence

from langchain_core.documents import Document


def _key(doc: Document) -> tuple:
    """Un chunk = son texte à un endroit précis : même texte sur deux pages = deux chunks."""
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Document]],
    *,
    weights: Sequence[float] | None = None,
    rrf_constant: float = 60,
) -> list[Document]:
    """Fusionne plusieurs classements en un seul, sans doublons.

    À score égal, l'ordre de première apparition (classements pris dans l'ordre) départage.
    """
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings):
        raise ValueError("Il faut un poids par classement")

    scores: dict[tuple, float] = {}
    docs: dict[tuple, Document] = {}
    for ranking, weight in zip(rankings, weights):
        if weight == 0:
            continue
        for rank, doc in enumerate(ranking, start=1):
            key = _key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + weight / (rrf_constant + rank)

    order = list(docs)  # ordre de première apparition
    return [docs[key] for key in sorted(order, key=lambda key: -scores[key])]
