from evals.visual_eval import evaluate, summary
from rag_chain.generation import Answer, Citation, RAGResult
from langchain_core.documents import Document

ITEMS = [{"question": "Q1", "reference_answer": "R", "source": "a.pdf", "pages": [2]},
         {"question": "Q2", "reference_answer": "R", "source": "a.pdf", "pages": [5]}]


class Chain:
    def run(self, question):
        return RAGResult(Answer("Réponse", (Citation("a.pdf", 2),), True),
                         [Document(page_content="", metadata={"source": "a.pdf", "page": 1})])


def test_moyennes_par_critere(structured_llm):
    results = evaluate(Chain(), ITEMS, structured_llm({"correct": True, "reason": "ok"}))
    assert [r["question"] for r in results] == ["Q1", "Q2"]
    assert summary(results) == {"hit@1": 0.5, "hit@5": 0.5, "mrr": 0.5, "citation_ok": 0.5, "correctness": 1.0}
