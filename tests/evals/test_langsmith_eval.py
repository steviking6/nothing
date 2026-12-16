"""Cible et évaluateurs des expériences LangSmith (aucun appel réseau)."""

from dataclasses import dataclass

import pytest
from langchain_core.documents import Document

from evals.langsmith_eval import (
    answered,
    citation_ok,
    correctness_evaluator,
    hit_at,
    make_target,
    mrr,
    no_answer_ok,
)
from rag_chain.generation import Answer, Citation, RAGResult


@dataclass
class FakeChain:
    result: RAGResult

    def __post_init__(self):
        self.questions = []

    def run(self, question):
        self.questions.append(question)
        return self.result


DOCS = [
    Document(page_content="a", metadata={"source": "/data/raw/a.pdf", "page": 0}),
    Document(page_content="b", metadata={"source": "C:\\data\\b.pdf", "page": 4}),
]
ANSWER = Answer(text="Réponse.", citations=(Citation("b.pdf", 5),), answerable=True)
NO_ANSWER = Answer(text="Je ne sais pas.", citations=(), answerable=False)


# --- cible -------------------------------------------------------------------------------------

def test_target_serialise_reponse_citations_et_chunks():
    chain = FakeChain(RAGResult(answer=ANSWER, docs=DOCS))
    out = make_target(chain)({"question": "Q ?"})
    assert chain.questions == ["Q ?"]
    assert out == {
        "answer": "Réponse.",
        "answerable": True,
        "citations": [{"source": "b.pdf", "page": 5}],
        # Nom de fichier seul et numérotation humaine, comme dans golden.jsonl.
        "retrieved": [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 5}],
    }


# --- retrieval ---------------------------------------------------------------------------------

REF = {"reference_answer": "R", "source": "b.pdf", "pages": [5]}


def outputs(retrieved=(), citations=(), answerable=True, answer="Réponse."):
    return {"answer": answer, "answerable": answerable, "citations": list(citations), "retrieved": list(retrieved)}


def test_hit_at():
    out = outputs(retrieved=[{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 5}])
    assert hit_at(1)({}, out, REF) == {"key": "hit@1", "score": 0.0}
    assert hit_at(2)({}, out, REF) == {"key": "hit@2", "score": 1.0}


def test_hit_at_a_un_nom_distinct_par_k():
    assert hit_at(5).__name__ == "hit@5" and hit_at(10).__name__ == "hit@10"


def test_hit_at_refuse_k_nul():
    with pytest.raises(ValueError):
        hit_at(0)


def test_hit_at_bonne_page_mauvais_fichier():
    out = outputs(retrieved=[{"source": "a.pdf", "page": 5}])
    assert hit_at(5)({}, out, REF)["score"] == 0.0


def test_hit_at_plusieurs_pages_attendues():
    out = outputs(retrieved=[{"source": "b.pdf", "page": 6}])
    assert hit_at(5)({}, out, {**REF, "pages": [5, 6]})["score"] == 1.0


def test_mrr():
    out = outputs(retrieved=[{"source": "a.pdf", "page": 1}, {"source": "a.pdf", "page": 2},
                             {"source": "b.pdf", "page": 5}])
    assert mrr({}, out, REF) == {"key": "mrr", "score": pytest.approx(1 / 3)}
    assert mrr({}, outputs(retrieved=[]), REF)["score"] == 0.0


# --- génération --------------------------------------------------------------------------------

def test_citation_ok():
    assert citation_ok({}, outputs(citations=[{"source": "b.pdf", "page": 5}]), REF) == {"key": "citation_ok",
                                                                                         "score": 1.0}
    assert citation_ok({}, outputs(citations=[{"source": "b.pdf", "page": 4}]), REF)["score"] == 0.0
    assert citation_ok({}, outputs(citations=[{"source": "a.pdf", "page": 5}]), REF)["score"] == 0.0


def test_citation_ok_suffit_d_une_citation_juste():
    cites = [{"source": "a.pdf", "page": 1}, {"source": "b.pdf", "page": 5}]
    assert citation_ok({}, outputs(citations=cites), REF)["score"] == 1.0


def test_citation_ok_sans_reponse():
    out = outputs(citations=[{"source": "b.pdf", "page": 5}], answerable=False)
    assert citation_ok({}, out, REF)["score"] == 0.0


def test_answered():
    assert answered({}, outputs(), REF) == {"key": "answered", "score": 1.0}
    assert answered({}, outputs(answerable=False), REF)["score"] == 0.0


def test_no_answer_ok():
    assert no_answer_ok({}, outputs(answerable=False), {"answerable": False}) == {"key": "no_answer_ok",
                                                                                   "score": 1.0}
    assert no_answer_ok({}, outputs(answerable=True), {"answerable": False})["score"] == 0.0


# --- juge LLM ----------------------------------------------------------------------------------

def test_correctness_appelle_le_juge(structured_llm):
    llm = structured_llm({"correct": True, "reason": "même idée"})
    result = correctness_evaluator(llm)({"question": "Q ?"}, outputs(answer="DDS."), REF)
    assert result == {"key": "correctness", "score": 1.0, "comment": "même idée"}
    prompt = " ".join(str(m.content) for m in llm.calls[0])
    assert "Q ?" in prompt and "DDS." in prompt and "R" in prompt


def test_correctness_reponse_incorrecte(structured_llm):
    llm = structured_llm({"correct": False, "reason": "contredit la référence"})
    result = correctness_evaluator(llm)({"question": "Q ?"}, outputs(), REF)
    assert result["score"] == 0.0 and result["comment"] == "contredit la référence"


def test_correctness_sans_reponse_n_appelle_pas_le_juge(structured_llm):
    llm = structured_llm({"correct": True, "reason": "x"})
    result = correctness_evaluator(llm)({"question": "Q ?"}, outputs(answerable=False), REF)
    assert result["score"] == 0.0 and llm.calls == []


def test_correctness_sortie_illisible(structured_llm):
    llm = structured_llm(lambda messages: None)
    result = correctness_evaluator(llm)({"question": "Q ?"}, outputs(), REF)
    assert result["score"] == 0.0
