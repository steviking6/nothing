import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.retrieval.translation import TranslatingRetriever, detect_kb_language, translate_question


def chunk(text, source, page):
    return Document(page_content=text, metadata={"source": f"/data/{source}", "page": page})


# --- detect_kb_language -----------------------------------------------------

def test_un_appel_par_document_et_langue_majoritaire(scripted_llm):
    chunks = [chunk("hello", "a.pdf", 0), chunk("world", "a.pdf", 1),
              chunk("bonjour", "b.pdf", 0), chunk("good", "c.pdf", 0)]
    answers = {"hello": "English", "bonjour": "French", "good": "English"}
    llm = scripted_llm(lambda p: next(v for k, v in answers.items() if k in p))
    assert detect_kb_language(chunks, llm) == "English"
    assert len(llm.prompts) == 3          # un appel par document, pas par chunk


def test_extraits_du_debut_du_milieu_et_de_la_fin(scripted_llm):
    chunks = [chunk(f"texte numero {i}", "a.pdf", i) for i in range(9)]
    llm = scripted_llm(lambda p: "English")
    detect_kb_language(chunks, llm)
    prompt = llm.prompts[0]
    assert "texte numero 0" in prompt and "texte numero 4" in prompt and "texte numero 8" in prompt
    assert "texte numero 1" not in prompt


def test_reponse_normalisee(scripted_llm):
    llm = scripted_llm(lambda p: "  english.\nThe text is in English.")
    assert detect_kb_language([chunk("x", "a.pdf", 0)], llm) == "English"


def test_egalite_departagee_par_l_ordre_des_documents(scripted_llm):
    chunks = [chunk("bonjour", "a.pdf", 0), chunk("hello", "b.pdf", 0)]
    llm = scripted_llm(lambda p: "French" if "bonjour" in p else "English")
    assert detect_kb_language(chunks, llm) == "French"


def test_base_vide_refusee(scripted_llm):
    with pytest.raises(ValueError):
        detect_kb_language([], scripted_llm(lambda p: "English"))


# --- translate_question -----------------------------------------------------

def test_traduction(scripted_llm):
    llm = scripted_llm(lambda p: "  What is middleware?  ")
    assert translate_question("Qu'est-ce qu'un middleware ?", "English", llm) == "What is middleware?"
    assert "Qu'est-ce qu'un middleware ?" in llm.prompts[0] and "English" in llm.prompts[0]


def test_reponse_vide_garde_la_question(scripted_llm):
    assert translate_question("Qu'est-ce que ROS ?", "English", scripted_llm(lambda p: "  ")) == "Qu'est-ce que ROS ?"


# --- TranslatingRetriever ---------------------------------------------------

class RecordingRetriever(BaseRetriever):
    queries: list = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        return [Document(page_content=query, metadata={"source": "a.pdf", "page": 0})]


def test_le_retriever_cherche_avec_la_question_traduite(scripted_llm):
    inner = RecordingRetriever(queries=[])
    r = TranslatingRetriever(retriever=inner, language="English", llm=scripted_llm(lambda p: "What is ROS?"))
    assert isinstance(r, BaseRetriever)
    docs = r.invoke("Qu'est-ce que ROS ?")
    assert inner.queries == ["What is ROS?"]
    assert docs[0].page_content == "What is ROS?"       # résultats transmis tels quels


def test_si_la_traduction_echoue_on_cherche_avec_la_question_d_origine(scripted_llm):
    inner = RecordingRetriever(queries=[])
    llm = scripted_llm(lambda p: RuntimeError("429 RESOURCE_EXHAUSTED"))
    TranslatingRetriever(retriever=inner, language="English", llm=llm).invoke("Qu'est-ce que ROS ?")
    assert inner.queries == ["Qu'est-ce que ROS ?"]
