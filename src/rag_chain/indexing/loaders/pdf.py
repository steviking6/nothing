"""Chargement des PDF (loader retenu dans le notebook 01 : PyMuPDF)."""

import logging
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from rag_chain.config import DEFAULT_INDEXING_SETTINGS
from rag_chain.indexing.loaders.overlays import keep_last_overlay_steps, overlay_report

logger = logging.getLogger(__name__)


def load_pdfs(
    directory: str | Path,
    *,
    glob: str = DEFAULT_INDEXING_SETTINGS.pdf_glob,
    drop_overlay_steps: bool = DEFAULT_INDEXING_SETTINGS.drop_overlay_steps,
    overlay_coverage: float = DEFAULT_INDEXING_SETTINGS.overlay_coverage,
    excluded_pages: tuple[tuple[str, tuple[int, ...]], ...] = DEFAULT_INDEXING_SETTINGS.excluded_pages,
) -> list[Document]:
    """Charge tous les PDF d'un dossier (sous-dossiers compris), un `Document` par page.

    PyMuPDF n'extrait que le texte affiché : contrairement à PyPDF, il ignore le texte
    caché des animations Beamer. Les étapes intermédiaires d'une animation sont ensuite
    retirées (sauf si `drop_overlay_steps=False`), en gardant le numéro de page d'origine.

    Les pages de `excluded_pages` (fichier, pages à partir de 1) sont écartées après ce retrait : exclure
    la dernière étape d'une animation ne fait donc pas revenir les étapes précédentes.

    Un PDF illisible lève une erreur : on préfère échouer que d'indexer un corpus incomplet.

    Returns:
        Les pages triées par fichier puis par page. `metadata["page"]` commence à 0.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {directory}")

    pages: list[Document] = []
    for path in sorted(p for p in directory.glob(glob) if p.is_file()):
        pages.extend(PyMuPDFLoader(str(path.resolve())).load())

    if drop_overlay_steps:
        pages, dropped = keep_last_overlay_steps(pages, threshold=overlay_coverage)
        logger.info(overlay_report(pages, dropped))

    excluded = {(name, page) for name, numbers in excluded_pages for page in numbers}
    kept = [d for d in pages if (Path(d.metadata["source"]).name, d.metadata["page"] + 1) not in excluded]
    if len(kept) < len(pages):
        logger.info("%d pages périmées exclues de l'index", len(pages) - len(kept))
    pages = kept
    return sorted(pages, key=lambda d: (d.metadata["source"], d.metadata["page"]))
