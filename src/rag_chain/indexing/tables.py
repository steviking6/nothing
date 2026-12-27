"""Tableaux en HTML : la structure (lignes, colonnes, fusions) reste lisible par le LLM.

Le HTML sert à **répondre** ; pour **chercher**, on utilise `Table.search_text` (colonnes et libellés, sans balises).
Le HTML reçu (LLM, donc indirectement un PDF inconnu) est relu et réécrit : seules restent les balises
`table`, `tr`, `th`, `td` et les attributs `rowspan` et `colspan`.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser

_MAX_SPAN = 200


@dataclass(frozen=True)
class Cell:
    text: str
    header: bool = False
    rowspan: int = 1
    colspan: int = 1

    def to_html(self) -> str:
        tag = "th" if self.header else "td"
        spans = "".join(f' {name}="{n}"' for name, n in (("rowspan", self.rowspan), ("colspan", self.colspan)) if n > 1)
        return f"<{tag}{spans}>{escape(self.text, quote=False)}</{tag}>"


Row = tuple[Cell, ...]


def _row_html(row: Row) -> str:
    return f"<tr>{''.join(cell.to_html() for cell in row)}</tr>"


@dataclass(frozen=True)
class Table:
    rows: tuple[Row, ...]

    @property
    def _header_count(self) -> int:
        """Lignes d'en-tête : les premières entièrement en `th`, sinon la première ligne, avec leurs fusions."""
        count = 0
        while count < len(self.rows) and all(cell.header for cell in self.rows[count]):
            count += 1
        count = max(count, 1)
        return max(count, *(i + cell.rowspan for i in range(count) for cell in self.rows[i]))

    def to_html(self) -> str:
        return f"<table>{''.join(map(_row_html, self.rows))}</table>"

    def split(self, max_chars: int) -> list["Table"]:
        """Morceaux d'au plus `max_chars`, en-tête répété. Des lignes fusionnées ne sont jamais séparées :
        un tel groupe, ou une ligne trop longue, peut donc dépasser la limite."""
        if len(self.to_html()) <= max_chars:
            return [self]
        header, body = self.rows[: self._header_count], self.rows[self._header_count:]
        if not body:
            return [self]

        groups: list[list[Row]] = []
        open_until = 0   # première ligne libre de toute fusion commencée plus haut
        for i, row in enumerate(body):
            if i >= open_until:
                groups.append([])
            groups[-1].append(row)
            open_until = max(open_until, *(i + cell.rowspan for cell in row))

        base = len(Table(header).to_html())
        parts: list[list[Row]] = []
        size = 0
        for group in groups:
            length = sum(len(_row_html(row)) for row in group)
            if not parts or base + size + length > max_chars:
                parts.append([])
                size = 0
            parts[-1].extend(group)
            size += length
        return [Table((*header, *part)) for part in parts]

    def search_text(self) -> str:
        """Noms des colonnes et libellés des lignes : ce qu'une question a des chances de citer."""
        header = [cell.text for row in self.rows[: self._header_count] for cell in row if cell.text]
        labels = [row[0].text for row in self.rows[self._header_count:] if row[0].text]
        return "\n".join(filter(None, (" | ".join(header), " ; ".join(labels))))


def _span(value: str | None) -> int:
    try:
        return min(max(int(value or 1), 1), _MAX_SPAN)
    except ValueError:
        return 1


class _TableParser(HTMLParser):
    """Lit le premier niveau d'un tableau, balises fermantes oubliées comprises."""

    _IGNORED = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[Row] = []
        self._row: list[Cell] | None = None
        self._cell: tuple[bool, int, int, list[str]] | None = None
        self._ignoring = 0

    def end_cell(self) -> None:
        if self._cell is not None and self._row is not None:
            header, rowspan, colspan, texts = self._cell
            self._row.append(Cell(" ".join("".join(texts).split()), header, rowspan, colspan))
        self._cell = None

    def end_row(self) -> None:
        self.end_cell()
        if self._row:
            self.rows.append(tuple(self._row))
        self._row = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._IGNORED:
            self._ignoring += 1
        elif tag == "tr":
            self.end_row()
            self._row = []
        elif tag in ("td", "th"):
            self.end_cell()
            if self._row is None:
                self._row = []
            spans = dict(attrs)
            self._cell = (tag == "th", _span(spans.get("rowspan")), _span(spans.get("colspan")), [])
        elif tag in ("br", "p", "li") and self._cell:
            self._cell[3].append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._IGNORED:
            self._ignoring = max(0, self._ignoring - 1)
        elif tag in ("td", "th"):
            self.end_cell()
        elif tag in ("tr", "table"):
            self.end_row()

    def handle_data(self, data: str) -> None:
        if self._cell and not self._ignoring:
            self._cell[3].append(data)


def parse_table(html: str) -> Table | None:
    """Le tableau décrit par `html`, ou None s'il n'y en a pas ou s'il est vide."""
    parser = _TableParser()
    parser.feed(html)
    parser.close()
    parser.end_row()
    if not any(cell.text for row in parser.rows for cell in row):
        return None
    return Table(tuple(parser.rows))


def rows_to_html(rows: Sequence[Sequence[str | None]]) -> Table:
    """Tableau extrait par PyMuPDF (texte exact). Une cellule couverte par une fusion vaut None : elle reste vide.
    Les lignes et colonnes entièrement vides, fréquentes dans cette extraction, sont retirées."""
    texts = [[" ".join((text or "").split()) for text in row] for row in rows]
    texts = [row for row in texts if any(row)]
    used = [c for c in range(max(map(len, texts), default=0)) if any(row[c] for row in texts)]
    return Table(tuple(tuple(Cell(row[c], header=i == 0) for c in used) for i, row in enumerate(texts)))


# --- contrôle des chiffres ---------------------------------------------------------------------

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_GROUPED = re.compile(r"(?<!\d)\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)(?:[.,]\d+)?")   # 1 250,50


def _digits(number: str) -> str:
    return re.sub(r"\D", "", number)


def missing_numbers(table: Table, page_text: str) -> set[str]:
    """Nombres du tableau absents du texte extrait de la page, donc sans doute mal lus.

    Les séparateurs (virgule, point, espace) sont ignorés. Deux nombres exacts mais intervertis entre deux
    cellules ne sont pas détectés.
    """
    known = {_digits(n) for pattern in (_NUMBER, _GROUPED) for n in pattern.findall(page_text)}
    missing = set()
    for cell in (cell for row in table.rows for cell in row):
        grouped = [n for n in _GROUPED.findall(cell.text) if _digits(n) in known]
        rest = cell.text
        for number in grouped:
            rest = rest.replace(number, " ")
        missing.update(n for n in _NUMBER.findall(rest) if _digits(n) not in known)
    return missing
