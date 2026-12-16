"""Expériences LangSmith : la chaîne RAG évaluée sur le jeu doré et sur les questions hors corpus.

Usage (après `python -m evals.langsmith_dataset`) :
    python -m evals.langsmith_eval [--method dense|hybrid] [--k 10] [--translate] [--prefix nom]

Évaluateurs :
- retrieval (code, vérité terrain = source + pages) : hit@1, hit@5, hit@k, mrr ;
- génération (code) : answered (une réponse a été donnée), citation_ok (une citation tombe sur une page
  attendue) ; sur les questions hors corpus : no_answer_ok ;
- génération (juge LLM) : correctness, la réponse contient-elle l'essentiel de la réponse de référence.
"""

import argparse
import logging
import sys
from pathlib import PurePosixPath
from typing import Any, Callable

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from evals.metrics.retrieval import hit_at_k, reciprocal_rank

logger = logging.getLogger(__name__)

JUDGE_MODEL = "gemini-3.8-flash"


# --- cible -------------------------------------------------------------------------------------

def _name(source: Any) -> str:
    return PurePosixPath(str(source).replace("\\", "/")).name


def make_target(chain: Any) -> Callable[[dict], dict]:
    """Cible LangSmith : question → réponse, citations et chunks retrouvés (sérialisables en JSON).

    Les chunks sont décrits comme dans golden.jsonl : nom de fichier et page en numérotation humaine.
    """

    def target(inputs: dict) -> dict:
        result = chain.run(inputs["question"])
        return {
            "answer": result.answer.text,
            "answerable": result.answer.answerable,
            "citations": [{"source": c.source, "page": c.page} for c in result.answer.citations],
            "retrieved": [{"source": _name(d.metadata.get("source")), "page": int(d.metadata.get("page", 0)) + 1}
                          for d in result.docs],
        }

    return target


# --- retrieval ---------------------------------------------------------------------------------

def _as_docs(retrieved: list[dict]) -> list[Document]:
    """Revient à la convention des loaders (page à partir de 0) pour réutiliser `evals.metrics.retrieval`."""
    return [Document(page_content="", metadata={"source": r["source"], "page": r["page"] - 1}) for r in retrieved]


def hit_at(k: int) -> Callable[[dict, dict, dict], dict]:
    if k <= 0:
        raise ValueError("k doit être strictement positif")
    key = f"hit@{k}"

    def evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        docs = _as_docs(outputs["retrieved"])
        return {"key": key, "score": hit_at_k(docs, reference_outputs["source"], reference_outputs["pages"], k)}

    evaluator.__name__ = key
    return evaluator


def mrr(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    docs = _as_docs(outputs["retrieved"])
    return {"key": "mrr", "score": reciprocal_rank(docs, reference_outputs["source"], reference_outputs["pages"])}


# --- génération (code) -------------------------------------------------------------------------

def answered(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "answered", "score": float(bool(outputs["answerable"]))}


def citation_ok(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    ok = outputs["answerable"] and any(
        c["source"] == _name(reference_outputs["source"]) and c["page"] in reference_outputs["pages"]
        for c in outputs["citations"]
    )
    return {"key": "citation_ok", "score": float(ok)}


def no_answer_ok(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    return {"key": "no_answer_ok", "score": float(not outputs["answerable"])}


# --- génération (juge LLM) ---------------------------------------------------------------------

JUDGE_PROMPT = """You grade answers produced by a course assistant.

Given a question, a reference answer written by a teacher, and the assistant's answer, decide whether the
assistant's answer is correct: it must contain the essential information of the reference answer and must not
contradict it. Extra correct details are fine. The two answers may be in different languages; judge the meaning,
not the wording."""


class Verdict(BaseModel):
    correct: bool = Field(description="True if the answer contains the essential information and no contradiction")
    reason: str = Field(description="One short sentence justifying the verdict")


def correctness_evaluator(llm: Any) -> Callable[[dict, dict, dict], dict]:
    """Juge LLM. Une absence de réponse vaut 0 sans appel au juge."""

    def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if not outputs["answerable"]:
            return {"key": "correctness", "score": 0.0, "comment": "pas de réponse"}
        messages = [
            SystemMessage(JUDGE_PROMPT),
            HumanMessage(
                f"Question: {inputs['question']}\n\n"
                f"Reference answer: {reference_outputs['reference_answer']}\n\n"
                f"Assistant's answer: {outputs['answer']}"
            ),
        ]
        verdict = llm.with_structured_output(Verdict).invoke(messages)
        if not isinstance(verdict, Verdict):
            logger.warning("Verdict illisible : %r", verdict)
            return {"key": "correctness", "score": 0.0, "comment": "verdict illisible"}
        return {"key": "correctness", "score": float(verdict.correct), "comment": verdict.reason}

    return correctness


# --- ligne de commande -------------------------------------------------------------------------

def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--translate", action="store_true", help="traduire la question (désactivé par défaut)")
    parser.add_argument("--prefix", help="préfixe de l'expérience (par défaut : méthode-k-trad)")
    parser.add_argument("--pdf-dir", default="data/raw")
    parser.add_argument("--max-concurrency", type=int, default=2, help="appels en parallèle (quota Gemini)")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langsmith import evaluate

    from evals.langsmith_dataset import GOLDEN_DATASET, UNANSWERABLE_DATASET
    from rag_chain.config import DEFAULT_GENERATION_SETTINGS, RetrievalSettings
    from rag_chain.generation import RAGChain, generation_llm
    from rag_chain.retrieval import build_retriever

    load_dotenv()
    retrieval = RetrievalSettings(method=args.method, k=args.k, candidates=max(20, args.k),
                                  translate_question=args.translate)
    chain = RAGChain(retriever=build_retriever(args.pdf_dir, retrieval=retrieval), llm=generation_llm())
    target = make_target(chain)

    prefix = args.prefix or f"{args.method}-k{args.k}-{'trad' if args.translate else 'notrad'}"
    metadata = {
        "retriever": args.method, "k": args.k, "translate_question": args.translate,
        "generation_model": DEFAULT_GENERATION_SETTINGS.model, "judge_model": JUDGE_MODEL,
    }
    judge = ChatGoogleGenerativeAI(model=JUDGE_MODEL, temperature=0)
    hits = sorted({1, 5, args.k})

    evaluate(target, data=GOLDEN_DATASET, experiment_prefix=prefix, metadata=metadata,
             max_concurrency=args.max_concurrency,
             evaluators=[*(hit_at(k) for k in hits), mrr, answered, citation_ok, correctness_evaluator(judge)])
    evaluate(target, data=UNANSWERABLE_DATASET, experiment_prefix=prefix, metadata=metadata,
             max_concurrency=args.max_concurrency, evaluators=[no_answer_ok])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
