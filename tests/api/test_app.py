"""API HTTP du RAG : chaîne factice injectée, aucun appel réseau."""

import pytest
from fastapi.testclient import TestClient

from rag_chain.api.app import create_app
from rag_chain.config import DEFAULT_GENERATION_SETTINGS
from rag_chain.generation import Answer, Citation

ANSWER = Answer(text="Avec DDS.", citations=(Citation("lecture03.pdf", 46), Citation("lecture04.pdf", 8)),
                answerable=True)
NO_ANSWER = Answer(text=DEFAULT_GENERATION_SETTINGS.no_answer, citations=(), answerable=False)


class FakeChain:
    def __init__(self, answer=ANSWER):
        self.answer = answer
        self.questions = []

    def invoke(self, question):
        self.questions.append(question)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Factory:
    """Fabrique de chaîne comptant ses appels (la chaîne doit être construite une seule fois)."""

    def __init__(self, chain):
        self.chain = chain
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if isinstance(self.chain, Exception):
            raise self.chain
        return self.chain


def client_for(chain):
    return TestClient(create_app(Factory(chain)))


# --- santé et cycle de vie ---------------------------------------------------------------------

def test_health():
    with client_for(FakeChain()) as client:
        r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_la_chaine_n_est_pas_construite_a_la_creation_de_l_app():
    # Construire l'index appelle Gemini : ce doit être au démarrage du serveur, pas à l'import.
    factory = Factory(FakeChain())
    create_app(factory)
    assert factory.calls == 0


def test_la_chaine_est_construite_une_seule_fois():
    factory = Factory(FakeChain())
    with TestClient(create_app(factory)) as client:
        client.post("/ask", json={"question": "Q1 ?"})
        client.post("/ask", json={"question": "Q2 ?"})
    assert factory.calls == 1


def test_un_echec_de_construction_empeche_le_demarrage():
    # Mieux vaut un serveur qui ne démarre pas qu'un serveur qui répond sans index.
    with pytest.raises(RuntimeError):
        with TestClient(create_app(Factory(RuntimeError("quota")))):
            pass


# --- /ask --------------------------------------------------------------------------------------

def test_ask_renvoie_reponse_et_citations():
    chain = FakeChain()
    with client_for(chain) as client:
        r = client.post("/ask", json={"question": "Comment les nœuds se découvrent-ils ?"})
    assert r.status_code == 200
    assert r.json() == {
        "answer": "Avec DDS.",
        "answerable": True,
        "citations": [{"source": "lecture03.pdf", "page": 46}, {"source": "lecture04.pdf", "page": 8}],
    }
    assert chain.questions == ["Comment les nœuds se découvrent-ils ?"]


def test_ask_sans_reponse():
    with client_for(FakeChain(NO_ANSWER)) as client:
        r = client.post("/ask", json={"question": "Capitale de l'Australie ?"})
    assert r.status_code == 200
    assert r.json() == {"answer": DEFAULT_GENERATION_SETTINGS.no_answer, "answerable": False, "citations": []}


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "   \n "},
    {"question": 42},
    {"question": "x" * (DEFAULT_GENERATION_SETTINGS.max_question_chars + 1)},
])
def test_ask_question_invalide(payload):
    chain = FakeChain()
    with client_for(chain) as client:
        r = client.post("/ask", json=payload)
    assert r.status_code == 422
    assert chain.questions == []


def test_ask_question_a_la_longueur_maximale():
    chain = FakeChain()
    with client_for(chain) as client:
        r = client.post("/ask", json={"question": "x" * DEFAULT_GENERATION_SETTINGS.max_question_chars})
    assert r.status_code == 200


def test_ask_panne_du_llm():
    secret = "403 API key AQ.secret invalid"
    with client_for(FakeChain(RuntimeError(secret))) as client:
        r = client.post("/ask", json={"question": "Question ?"})
    assert r.status_code == 503
    assert secret not in r.text and "AQ." not in r.text   # aucun détail interne ne fuit


# --- fabrique par défaut -----------------------------------------------------------------------

def test_fabrique_par_defaut_lit_le_dossier_des_pdf(monkeypatch):
    import rag_chain.api.app as app_module

    seen = {}
    monkeypatch.setenv("RAG_PDF_DIR", "/corpus")
    monkeypatch.setattr(app_module, "build_retriever", lambda pdf_dir: seen.setdefault("pdf_dir", pdf_dir))
    monkeypatch.setattr(app_module, "generation_llm", lambda: "llm")
    chain = app_module.default_chain()
    assert seen["pdf_dir"] == "/corpus"
    assert chain.retriever == "/corpus" and chain.llm == "llm"


def test_fabrique_par_defaut_dossier_par_defaut(monkeypatch):
    import rag_chain.api.app as app_module

    seen = {}
    monkeypatch.delenv("RAG_PDF_DIR", raising=False)
    monkeypatch.setattr(app_module, "build_retriever", lambda pdf_dir: seen.setdefault("pdf_dir", pdf_dir))
    monkeypatch.setattr(app_module, "generation_llm", lambda: "llm")
    app_module.default_chain()
    assert seen["pdf_dir"] == "data/raw"
