"""Validation d'un jeu de questions (golden.jsonl, synthetic.jsonl) contre les pages indexées.

Usage :
    python -m evals.validation evals/datasets/golden.jsonl [dossier_des_pdf]

Format d'une ligne : {"question", "reference_answer", "source", "pages"}, avec `source` le nom
du fichier PDF et `pages` en numérotation humaine (à partir de 1).
"""

import json
import sys
from pathlib import Path, PurePosixPath

from langchain_core.documents import Document

REQUIRED = ("question", "reference_answer", "source", "pages")


def _name(source: str) -> str:
    return PurePosixPath(str(source).replace("\\", "/")).name


def _normalize(question: str) -> str:
    return " ".join(question.lower().split())


def validate_dataset(items: list[dict], indexed_pages: list[Document]) -> list[str]:
    """Liste des erreurs (vide = jeu valide). Les lignes sont numérotées à partir de 1."""
    indexed: dict[str, set[int]] = {}
    for d in indexed_pages:
        indexed.setdefault(_name(d.metadata["source"]), set()).add(int(d.metadata["page"]) + 1)

    errors: list[str] = []
    seen: dict[str, int] = {}
    for line, item in enumerate(items, start=1):
        err = lambda msg: errors.append(f"ligne {line} : {msg}")

        missing = [f for f in REQUIRED if f not in item]
        if missing:
            err(f"champ(s) manquant(s) : {', '.join(missing)}")
            continue

        question = str(item["question"])
        if not question.strip():
            err("question vide")
        elif _normalize(question) in seen:
            err(f"question en double (déjà ligne {seen[_normalize(question)]})")
        else:
            seen[_normalize(question)] = line

        source = _name(item["source"])
        pages = item["pages"]
        if source not in indexed:
            err(f"source inconnue : {source} (indexées : {', '.join(sorted(indexed))})")
            continue
        if not isinstance(pages, list) or not pages or not all(type(p) is int for p in pages):
            err(f"`pages` doit être une liste non vide d'entiers, reçu : {pages!r}")
            continue

        for p in pages:
            if p in indexed[source]:
                continue
            if p < 1:
                err(f"page {p} : les pages commencent à 1")
                continue
            following = [q for q in sorted(indexed[source]) if q > p]
            if following:
                err(f"page {p} de {source} non indexée (étape d'animation ?) : "
                    f"annoter la page {following[0]}, la suivante indexée")
            else:
                err(f"page {p} hors de {source} (dernière page indexée : {max(indexed[source])})")
    return errors


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    dataset = Path(argv[0])
    pdf_dir = Path(argv[1]) if len(argv) > 1 else Path("data/raw")

    from rag_chain.indexing.loaders import load_pdfs  # seulement pour la ligne de commande

    items = [json.loads(l) for l in dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    errors = validate_dataset(items, load_pdfs(pdf_dir))
    for e in errors:
        print(e)
    print(f"{dataset.name} : {len(items)} questions, {len(errors)} erreur(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
