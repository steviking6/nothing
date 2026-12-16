"""Envoi des jeux d'évaluation locaux dans LangSmith.

Usage :
    python -m evals.langsmith_dataset [dossier_des_pdf]

Les fichiers locaux restent la source de vérité : on corrige `golden.jsonl`, puis on relance ce script.
Un dataset n'est réécrit que si son contenu a changé (chaque réécriture crée une version LangSmith).

- `evals/datasets/golden.jsonl` → dataset `rag-chain-golden` (validé avant l'envoi) ;
- `evals/datasets/golden_unanswerable.jsonl` → dataset `rag-chain-unanswerable`.
"""

import json
import sys
from pathlib import Path
from typing import Any

GOLDEN_DATASET = "rag-chain-golden"
UNANSWERABLE_DATASET = "rag-chain-unanswerable"
DATASETS_DIR = Path(__file__).parent / "datasets"


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def golden_examples(items: list[dict]) -> list[dict]:
    """Une question du jeu doré → exemple LangSmith ; (source, pages) sert de vérité terrain au retrieval."""
    return [
        {
            "inputs": {"question": it["question"]},
            "outputs": {"reference_answer": it["reference_answer"], "source": it["source"], "pages": it["pages"]},
            "metadata": {"source": it["source"]},
        }
        for it in items
    ]


def unanswerable_examples(items: list[dict]) -> list[dict]:
    """Question hors corpus → exemple LangSmith dont la seule attente est l'absence de réponse."""
    return [
        {
            "inputs": {"question": it["question"]},
            "outputs": {"answerable": False},
            "metadata": {"kind": it.get("kind", "")},
        }
        for it in items
    ]


def _key(inputs: Any, outputs: Any, metadata: Any) -> str:
    # LangSmith range tout exemple sans split dans le split "base" et l'écrit dans ses métadonnées.
    metadata = {"dataset_split": ["base"], **(metadata or {})}
    return json.dumps([inputs, outputs, metadata], sort_keys=True, ensure_ascii=False)


def sync_dataset(client: Any, name: str, examples: list[dict], *, description: str | None = None) -> str:
    """Aligne le dataset `name` sur `examples` ; renvoie "created", "updated" ou "unchanged".

    L'ordre des exemples n'est pas pris en compte. En cas de changement, tous les anciens exemples sont
    supprimés puis les nouveaux créés (LangSmith garde l'historique des versions).
    """
    if not examples:
        raise ValueError(f"Aucun exemple à envoyer dans {name}")

    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name, description=description)
        client.create_examples(dataset_id=dataset.id, examples=examples)
        return "created"

    dataset = client.read_dataset(dataset_name=name)
    existing = list(client.list_examples(dataset_id=dataset.id))
    wanted = sorted(_key(e["inputs"], e["outputs"], e.get("metadata")) for e in examples)
    current = sorted(_key(e.inputs, e.outputs, e.metadata) for e in existing)
    if wanted == current:
        return "unchanged"

    if existing:
        client.delete_examples([e.id for e in existing])
    client.create_examples(dataset_id=dataset.id, examples=examples)
    return "updated"


def main(argv: list[str]) -> int:
    from dotenv import load_dotenv
    from langsmith import Client

    from evals.validation import validate_dataset
    from rag_chain.indexing.loaders import load_pdfs

    load_dotenv()
    pdf_dir = Path(argv[0]) if argv else Path("data/raw")

    golden = load_jsonl(DATASETS_DIR / "golden.jsonl")
    errors = validate_dataset(golden, load_pdfs(pdf_dir))
    if errors:
        print("\n".join(errors))
        print(f"golden.jsonl invalide ({len(errors)} erreur(s)) : rien n'est envoyé.")
        return 1
    unanswerable = load_jsonl(DATASETS_DIR / "golden_unanswerable.jsonl")

    client = Client()
    for name, examples, description in [
        (GOLDEN_DATASET, golden_examples(golden), "Questions annotées (source, pages, réponse de référence)"),
        (UNANSWERABLE_DATASET, unanswerable_examples(unanswerable), "Questions hors corpus : réponse attendue no_answer"),
    ]:
        print(f"{name} : {len(examples)} exemples, {sync_dataset(client, name, examples, description=description)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
