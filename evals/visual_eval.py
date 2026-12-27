"""Évaluation, sans LangSmith, des questions dont la réponse est dans un tableau ou une figure.

Usage :
    python -m evals.visual_eval [dossier_des_pdf]

Les PDF cités par `golden_visual.jsonl` sont importés comme ceux d'un utilisateur, dans `evals/results/library` :
le premier lancement lit leurs pages à tableau et à figure avec Gemini, les suivants réutilisent l'index.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evals.langsmith_dataset import DATASETS_DIR, load_jsonl
from evals.langsmith_eval import JUDGE_MODEL, citation_ok, correctness_evaluator, hit_at, make_target, mrr

OWNER = "eval"
LIBRARY_DIR = Path(__file__).parent / "results" / "library"


def evaluate(chain: Any, items: list[dict], judge: Any, workers: int = 4) -> list[dict]:
    """Pour chaque question : la réponse obtenue et ses notes."""
    target = make_target(chain)
    evaluators = [hit_at(1), hit_at(5), mrr, citation_ok, correctness_evaluator(judge)]

    def one(item: dict) -> dict:
        inputs = {"question": item["question"]}
        outputs = target(inputs)
        notes = [e(inputs, outputs, item) for e in evaluators]
        return {**inputs, "answer": outputs["answer"], "scores": {n["key"]: n["score"] for n in notes}}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, items))


def summary(results: list[dict]) -> dict[str, float]:
    return {key: sum(r["scores"][key] for r in results) / len(results) for key in results[0]["scores"]}


def main(argv: list[str]) -> int:
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI

    from rag_chain.generation import generation_llm
    from rag_chain.indexing.embeddings import gemini_embeddings
    from rag_chain.indexing.visuals import visual_llm
    from rag_chain.library import Library

    load_dotenv()
    pdf_dir = Path(argv[0] if argv else "data/raw")
    items = load_jsonl(DATASETS_DIR / "golden_visual.jsonl")
    library = Library(LIBRARY_DIR, embeddings=gemini_embeddings(), llm=visual_llm(), answer_llm=generation_llm())
    try:
        ready = {d.name for d in library.list(OWNER) if d.status == "ready"}
        for name in sorted({item["source"] for item in items} - ready):
            library.submit(OWNER, name, (pdf_dir / name).read_bytes())
        library.wait()
        if failed := [f"{d.name} : {d.error}" for d in library.list(OWNER) if d.status != "ready"]:
            print("Import impossible :", *failed, sep="\n  ")
            return 1
        results = evaluate(library.chain(OWNER), items, ChatGoogleGenerativeAI(model=JUDGE_MODEL, temperature=0))
    finally:
        library.close()
    for result in results:
        if result["scores"]["correctness"] == 0:
            print(f"À voir : {result['question']}\n  {result['answer']}")
    print(f"{len(results)} questions :", ", ".join(f"{k} {v:.3f}" for k, v in summary(results).items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
