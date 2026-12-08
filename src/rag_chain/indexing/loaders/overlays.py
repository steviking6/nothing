"""Retrait des étapes intermédiaires des diapos animées.

Une diapo qui se dévoile en plusieurs étapes (Beamer `\\pause`, builds Keynote exportés,
etc.) produit une page PDF par étape, et chaque étape contient le texte des précédentes.
Les garder toutes duplique le contenu dans l'index et fausse l'évaluation : la réponse
à une question se trouve alors sur plusieurs pages.

Règle : une page est une étape intermédiaire si la page suivante du même fichier
contient au moins `threshold` de ses mots et si elle n'est pas plus longue qu'elle.
On ne garde que la dernière étape (la plus complète), avec son numéro de page d'origine.
"""

import re
from collections import Counter
from itertools import groupby
from pathlib import PurePosixPath

from langchain_core.documents import Document

from rag_chain.config import DEFAULT_INDEXING_SETTINGS

# Seuil mesuré sur les cours du projet : voir IndexingSettings.overlay_coverage.
OVERLAY_COVERAGE = DEFAULT_INDEXING_SETTINGS.overlay_coverage

_WORD = re.compile(r"\w+")


def _words(text: str) -> Counter:
    return Counter(_WORD.findall(text.lower()))


def coverage(a: Counter, b: Counter) -> float:
    """Part des mots de `a` qu'on retrouve dans `b`, répétitions comprises."""
    total = sum(a.values())
    return sum((a & b).values()) / total if total else 1.0


def keep_last_overlay_steps(
    pages: list[Document], threshold: float = OVERLAY_COVERAGE
) -> tuple[list[Document], list[Document]]:
    """Retire les étapes intermédiaires des animations.

    Attend un `Document` par page avec `metadata["source"]` et `metadata["page"]`
    (ce que produisent PyMuPDFLoader et PyPDFLoader).

    Returns:
        (pages gardées, pages retirées), triées par fichier puis par page.
    """
    kept: list[Document] = []
    dropped: list[Document] = []
    ordered = sorted(pages, key=lambda d: (d.metadata["source"], d.metadata["page"]))
    for _, group in groupby(ordered, key=lambda d: d.metadata["source"]):
        group = list(group)
        words = [_words(d.page_content) for d in group]
        for i, page in enumerate(group):
            nxt = group[i + 1] if i + 1 < len(group) else None
            is_step = (
                nxt is not None
                and nxt.metadata["page"] == page.metadata["page"] + 1
                and len(page.page_content) <= len(nxt.page_content)
                and coverage(words[i], words[i + 1]) >= threshold
            )
            (dropped if is_step else kept).append(page)
    return kept, dropped


def overlay_report(kept: list[Document], dropped: list[Document]) -> str:
    """Résumé lisible : par fichier, pages gardées et numéros (à partir de 1) des pages retirées."""

    def name(d: Document) -> str:
        return PurePosixPath(str(d.metadata["source"]).replace("\\", "/")).name

    lines = [f"{len(dropped)} étapes intermédiaires retirées, {len(kept)} pages gardées"]
    for fichier in sorted({name(d) for d in kept} | {name(d) for d in dropped}):
        n_kept = sum(name(d) == fichier for d in kept)
        removed = [d.metadata["page"] + 1 for d in dropped if name(d) == fichier]
        lines.append(f"{fichier:<52} {n_kept:>3} gardées, {len(removed):>3} retirées : {removed}")
    return "\n".join(lines)
