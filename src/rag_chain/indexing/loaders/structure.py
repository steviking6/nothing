"""Type d'un PDF (slides ou document) et contenu de chaque page, sans appel à un LLM.

Le type du document décide du retrait des étapes d'animation ; le contenu de chaque page décide si elle doit
être lue comme une image (tableau, figure, scan).

Les décors (logo, bandeau, cadre du gabarit) reviennent à l'identique de page en page : ils sont ignorés.
Les seuils ci-dessous sont **calibrés** sur nos 7 cours et 5 PDF publics (articles, rapport, notice, norme). Une
page repérée à tort coûte un appel de lecture ; une page manquée garde son texte, mais perd son visuel.

PyMuPDF n'est pas compatible avec les threads : tout appel doit tenir `PDF_LOCK`. `analyze_pages` le prend page par
page, pour ne pas bloquer les autres requêtes pendant l'analyse d'un long document.
"""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from threading import RLock

import pymupdf

PDF_LOCK = RLock()

_SLIDE_SOFTWARE = re.compile(r"beamer|powerpoint|impress|keynote|google slides", re.IGNORECASE)
_SCREEN_RATIOS = (16 / 9, 16 / 10, 4 / 3)   # A4 paysage : 1,41 ; Letter paysage : 1,29
_RATIO_TOLERANCE = 0.02
_SLIDE_PAGES = 0.8            # part de pages au format écran

_SCAN_MAX_CHARS = 50          # au plus un numéro de page ou un tampon
_SCAN_MIN_AREA = 0.5
_FIGURE_MIN_AREA = 0.05       # part de la page ; en dessous : icône ou puce
_FIGURE_MIN_SHAPES = 6        # tracés propres à la page ; en dessous : cadre, filet, encadré
_DECOR_MIN_PAGES = 3
_DECOR_SHARE = 0.3

_TABLE_CAPTION = re.compile(r"^\s*(?:table|tableau)\s+(?:\d+|[A-Z]\d*|[IVX]+)\s*[.:]", re.IGNORECASE | re.MULTILINE)
_FIGURE_CAPTION = re.compile(r"^\s*(?:figure|fig\.)\s*(?:\d+|[A-Z]\d*)\s*[.:]", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class PageStructure:
    scanned: bool = False   # pas de texte : la page est une image
    table: bool = False
    figure: bool = False

    @property
    def visual(self) -> bool:
        """La page contient quelque chose que l'extraction de texte ne rend pas."""
        return self.scanned or self.table or self.figure


def is_slides(doc: pymupdf.Document) -> bool:
    """Logiciel de présentation dans les métadonnées, ou pages au format d'un écran.

    Les étiquettes de page répétées, signe d'une animation Beamer, ne suffisent pas : un rapport peut numéroter
    pareil sa couverture et sa page de titre.
    """
    metadata = doc.metadata or {}
    if _SLIDE_SOFTWARE.search(f"{metadata.get('creator') or ''} {metadata.get('producer') or ''}"):
        return True
    screen = sum(
        any(abs(page.rect.width / page.rect.height - ratio) <= _RATIO_TOLERANCE for ratio in _SCREEN_RATIOS)
        for page in doc
    )
    return screen >= _SLIDE_PAGES * len(doc)


def _shape_key(drawing: dict) -> tuple:
    return (drawing["type"], *(round(v) for v in drawing["rect"]))


def _decor(per_page: list[set]) -> set:
    """Éléments présents à l'identique sur assez de pages pour appartenir au gabarit."""
    counts = Counter(key for keys in per_page for key in keys)
    threshold = max(_DECOR_MIN_PAGES, _DECOR_SHARE * len(per_page))
    return {key for key, count in counts.items() if count >= threshold}


def _share(rect: pymupdf.Rect, page: pymupdf.Page) -> float:
    return abs(rect & page.rect) / abs(page.rect)


def page_tables(page: pymupdf.Page) -> list:
    """Tableaux quadrillés repérés par PyMuPDF, d'au moins deux lignes et deux colonnes."""
    return [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]


def _analyze_page(
    page: pymupdf.Page, images: list[dict], drawings: list[dict], image_decor: set, shape_decor: set
) -> PageStructure:
    text = page.get_text()
    largest = max((_share(pymupdf.Rect(im["bbox"]), page) for im in images if im["digest"] not in image_decor), default=0.0)
    if len(text.strip()) < _SCAN_MAX_CHARS and largest >= _SCAN_MIN_AREA:
        return PageStructure(scanned=True)

    own = [d["rect"] for d in drawings if _shape_key(d) not in shape_decor]
    tables = [pymupdf.Rect(t.bbox) for t in page_tables(page)] if own else []
    shapes = [r for r in own if not any(r in t + (-2, -2, 2, 2) for t in tables)]
    drawn = pymupdf.Rect()
    if shapes:
        # Pas `|=` : PyMuPDF ignore les rectangles d'aire nulle (traits horizontaux ou verticaux).
        drawn = pymupdf.Rect(min(r.x0 for r in shapes), min(r.y0 for r in shapes),
                             max(r.x1 for r in shapes), max(r.y1 for r in shapes))
    return PageStructure(
        table=bool(tables or _TABLE_CAPTION.search(text)),
        figure=bool(
            largest >= _FIGURE_MIN_AREA
            or (len(shapes) >= _FIGURE_MIN_SHAPES and _share(drawn, page) >= _FIGURE_MIN_AREA)
            or _FIGURE_CAPTION.search(text)
        ),
    )


def analyze_pages(doc: pymupdf.Document, pages: Iterable[int]) -> dict[int, PageStructure]:
    """Contenu des `pages` (à partir de 0). Les décors sont repérés sur ces pages seulement."""
    pages = list(pages)
    images, drawings = {}, {}
    for i in pages:
        with PDF_LOCK:
            images[i] = doc[i].get_image_info(hashes=True)
            drawings[i] = doc[i].get_drawings()
    image_decor = _decor([{im["digest"] for im in images[i]} for i in pages])
    shape_decor = _decor([{_shape_key(d) for d in drawings[i]} for i in pages])

    result = {}
    for i in pages:
        with PDF_LOCK:
            result[i] = _analyze_page(doc[i], images[i], drawings[i], image_decor, shape_decor)
    return result
