"""Import d'un PDF quelconque : de ses pages aux unités à indexer.

Une unité sépare ce qui sert à **chercher** (`search_texts`, un vecteur chacun) de ce qui sert à **répondre**
(`content`). Un tableau est cherché par son résumé et ses libellés, puis montré au LLM en HTML.

- Slides : étapes d'animation retirées. Autres documents : toutes les pages sont gardées.
- Texte : extrait par PyMuPDF, exact et gratuit.
- Tableaux, figures et scans : la page est lue par Gemini (un appel par page repérée).
"""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from rag_chain.config import DEFAULT_INDEXING_SETTINGS, DEFAULT_VISUAL_SETTINGS, IndexingSettings, VisualSettings
from rag_chain.indexing.loaders.overlays import keep_last_overlay_steps
from rag_chain.indexing.loaders.structure import PDF_LOCK, PageStructure, analyze_pages, is_slides, page_tables
from rag_chain.indexing.splitters import recursive_splitter
from rag_chain.indexing.tables import Table, missing_numbers, parse_table, rows_to_html
from rag_chain.indexing.visuals import PageReading, ReadResult, TableReading, read_page, render_page

logger = logging.getLogger(__name__)


class IngestError(ValueError):
    """Import refusé. Le message est destiné à l'utilisateur : aucun détail interne."""


@dataclass(frozen=True)
class Unit:
    page: int                       # à partir de 0
    kind: str                       # "text", "scan", "table" ou "figure"
    content: str                    # montré au LLM qui répond
    search_texts: tuple[str, ...]   # vectorisés


@dataclass(frozen=True)
class IngestResult:
    kind: str                       # "slides" ou "document"
    pages: int
    visual_pages: int
    date: str                       # date de création du PDF, vide si inconnue
    units: tuple[Unit, ...]
    warnings: tuple[str, ...]


def open_pdf(path: str | Path) -> pymupdf.Document:
    """Ouvre un PDF lisible, ou lève IngestError."""
    with PDF_LOCK:
        try:
            doc = pymupdf.open(path, filetype="pdf")
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
            raise IngestError("Ce fichier n'est pas un PDF lisible.") from error
        if doc.needs_pass:
            doc.close()
            raise IngestError("Ce PDF est protégé par un mot de passe.")
        if not len(doc):
            doc.close()
            raise IngestError("Ce PDF ne contient aucune page.")
        return doc


def _text_units(page: Document, kind: str, indexing: IndexingSettings) -> list[Unit]:
    chunks = recursive_splitter(indexing.chunk_size, indexing.chunk_overlap)([page])
    return [Unit(page.metadata["page"], kind, c.page_content, (c.page_content,)) for c in chunks]


def _questions(questions: list[str], settings: VisualSettings) -> tuple[str, ...]:
    return tuple(q.strip() for q in questions if q.strip()) if settings.questions else ()


def _checked_table(doc: pymupdf.Document, page: Document, reading: TableReading, alone: bool) -> tuple[Table | None, set[str]]:
    """Le tableau lu et ses chiffres non vérifiés. Si l'extraction exacte est disponible, elle remplace une lecture
    douteuse ; avec plusieurs tableaux, on ne sait pas lequel correspond : on garde la lecture et on avertit."""
    table = parse_table(reading.html)
    missing = missing_numbers(table, page.page_content) if table else set()
    if missing and alone:
        with PDF_LOCK:
            exact = [t.extract() for t in page_tables(doc[page.metadata["page"]])]
        if len(exact) == 1:
            return rows_to_html(exact[0]), set()
    return table, missing


def _visual_units(
    doc: pymupdf.Document, page: Document, reading: PageReading, settings: VisualSettings, scanned: bool
) -> tuple[list[Unit], list[str]]:
    number = page.metadata["page"]
    units, warnings = [], []
    for item in reading.tables:
        table, missing = _checked_table(doc, page, item, alone=len(reading.tables) == 1)
        if table is None:
            continue
        if missing and not scanned:   # dans un scan, aucun texte ne permet de vérifier
            warnings.append(f"page {number + 1} : chiffres d'un tableau à vérifier ({', '.join(sorted(missing)[:10])})")
        title, summary = item.title.strip(), item.summary.strip()
        for part in table.split(settings.table_max_chars):
            units.append(Unit(
                page=number,
                kind="table",
                content="\n".join(filter(None, (title, part.to_html()))),
                search_texts=("\n".join(filter(None, (title, summary, part.search_text()))),
                              *_questions(item.questions, settings)),
            ))
    for figure in reading.figures:
        if description := figure.description.strip():
            units.append(Unit(number, "figure", description, (description, *_questions(figure.questions, settings))))
    return units, warnings


def ingest_pdf(
    path: str | Path,
    llm: Any,
    *,
    settings: VisualSettings = DEFAULT_VISUAL_SETTINGS,
    indexing: IndexingSettings = DEFAULT_INDEXING_SETTINGS,
    reserve: Callable[[int], None] = lambda visual_pages: None,
) -> IngestResult:
    """Unités à indexer pour le PDF `path`.

    Args:
        llm: modèle multimodal avec `with_structured_output` (voir `visual_llm`). Il n'est appelé que pour les
            pages à tableau, à figure ou scannées.
        reserve: reçoit le nombre de pages à lire avant le premier appel ; lève IngestError pour refuser.

    Raises:
        IngestError: PDF refusé. Une panne du LLM remonte telle quelle : pas d'import incomplet.
    """
    doc = open_pdf(path)
    try:
        with PDF_LOCK:
            slides = is_slides(doc)
            total = len(doc)
            pages = PyMuPDFLoader(str(path)).load()
        if slides:
            pages, _ = keep_last_overlay_steps(pages, threshold=indexing.overlay_coverage)
        structures = analyze_pages(doc, [p.metadata["page"] for p in pages])
        visual = [p for p in pages if structures[p.metadata["page"]].visual]
        if len(visual) > settings.max_visual_pages:
            raise IngestError(
                f"{len(visual)} pages contiennent des tableaux, des figures ou des scans : "
                f"la limite est de {settings.max_visual_pages} par document.")
        if visual:
            reserve(len(visual))

        def read(page: Document) -> ReadResult | None:
            png = render_page(doc, page.metadata["page"], settings.image_max_side)
            return read_page(llm, png, page.page_content, questions=settings.questions)

        with ThreadPoolExecutor(settings.workers) as pool:
            jobs = [pool.submit(read, page) for page in visual]
            try:
                readings = {page.metadata["page"]: job.result() for page, job in zip(visual, jobs)}
            except Exception:
                pool.shutdown(cancel_futures=True)   # inutile de payer les pages suivantes
                raise

        units: list[Unit] = []
        warnings: list[str] = []
        for page in pages:
            number = page.metadata["page"]
            structure: PageStructure = structures[number]
            result = readings.get(number)
            reading = result.reading if result else None
            if structure.scanned and reading:
                text = Document(page_content=reading.transcription, metadata=page.metadata)
                units += _text_units(text, "scan", indexing)
            else:
                units += _text_units(page, "text", indexing)
            if result and result.rephrased:
                warnings.append(f"page {number + 1} : reformulée, car le modèle a refusé de la recopier")
            if reading:
                extra, notes = _visual_units(doc, page, reading, settings, structure.scanned)
                units += extra
                warnings += notes
            elif structure.visual:
                warnings.append(f"page {number + 1} : tableaux et images non lus")
    finally:
        with PDF_LOCK:
            doc.close()

    if not units:
        raise IngestError("Aucun contenu lisible dans ce PDF.")
    logger.info("%d pages, %d lues comme images, %d unités", total, len(visual), len(units))
    return IngestResult(
        kind="slides" if slides else "document",
        pages=total,
        visual_pages=len(visual),
        date=str(pages[0].metadata.get("creationdate") or ""),
        units=tuple(units),
        warnings=tuple(warnings),
    )
