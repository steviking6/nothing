"""Routes d'import de PDF et questions sur ses propres documents (aucun appel réseau)."""

import dataclasses

import pymupdf
import pytest
from fastapi.testclient import TestClient

from rag_chain.api.app import create_app
from rag_chain.api.security import SecuritySettings
from rag_chain.config import DEFAULT_LIBRARY_SETTINGS
from rag_chain.generation import Answer, Citation
from rag_chain.library import Library

ALICE, BOB = "a" * 32, "b" * 32
TEXT = "Git garde l'historique des versions du code source dans un depot partage."


class DemoChain:
    def invoke(self, question):
        return Answer(text="Démo.", citations=(Citation("cours.pdf", 1),), answerable=True)


def pdf(text=TEXT):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 60), text)
    return doc.tobytes()


@pytest.fixture
def client(tmp_path, fake_embeddings, structured_llm):
    llm = structured_llm({"answer": "Avec Git.", "citations": [1], "answerable": True})
    library = Library(tmp_path, embeddings=fake_embeddings, llm=structured_llm(None), answer_llm=llm,
                      settings=dataclasses.replace(DEFAULT_LIBRARY_SETTINGS, max_file_bytes=100_000))
    security = SecuritySettings(api_keys={"alice": ALICE, "bob": BOB}, per_client_per_minute=8)
    app = create_app(DemoChain, security_factory=lambda: security, library_factory=lambda: library)
    with TestClient(app) as client:
        client.library = library
        yield client


def upload(client, name="git.pdf", data=None, key=ALICE, content_type="application/pdf"):
    r = client.post("/documents", params={"name": name}, content=pdf() if data is None else data,
                    headers={"X-API-Key": key, "Content-Type": content_type})
    client.library.wait()
    return r


def ask(client, corpus=None, key=ALICE):
    body = {"question": "Où est l'historique ?"} | ({"corpus": corpus} if corpus else {})
    return client.post("/ask", json=body, headers={"X-API-Key": key})


def documents(client, key=ALICE):
    return client.get("/documents", headers={"X-API-Key": key}).json()


def test_importer_lister_interroger_supprimer(client):
    r = upload(client)
    assert r.status_code == 202 and r.json()["status"] == "processing"
    [doc] = documents(client)
    assert doc == {"id": r.json()["id"], "name": "git.pdf", "status": "ready", "error": None, "kind": "document",
                   "pages": 1, "visual_pages": 0, "warnings": []}
    assert client.get(f"/documents/{doc['id']}", headers={"X-API-Key": ALICE}).json() == doc
    answer = ask(client, "mine")
    assert answer.status_code == 200
    assert answer.json() == {"answer": "Avec Git.", "answerable": True, "citations": [{"source": "git.pdf", "page": 1}]}
    assert client.delete(f"/documents/{doc['id']}", headers={"X-API-Key": ALICE}).status_code == 204
    assert documents(client) == [] and ask(client, "mine").status_code == 409


def test_par_defaut_la_question_porte_sur_les_cours(client):
    upload(client)
    assert ask(client).json()["answer"] == ask(client, "demo").json()["answer"] == "Démo."


def test_corpus_inconnu(client):
    assert ask(client, "autre").status_code == 422


def test_isolation_entre_clients(client):
    doc_id = upload(client).json()["id"]
    assert documents(client, BOB) == []
    assert client.get(f"/documents/{doc_id}", headers={"X-API-Key": BOB}).status_code == 404
    assert client.delete(f"/documents/{doc_id}", headers={"X-API-Key": BOB}).status_code == 404
    assert ask(client, "mine", BOB).status_code == 409


@pytest.mark.parametrize("method, path", [
    ("POST", "/documents?name=a.pdf"), ("GET", "/documents"), ("GET", "/documents/x"), ("DELETE", "/documents/x")])
def test_cle_obligatoire(client, method, path):
    assert client.request(method, path, headers={"X-API-Key": "fausse"}).status_code == 401


def test_la_cle_est_verifiee_avant_la_taille_du_fichier(client):
    assert client.post("/documents?name=a.pdf", content=b"x" * 200_000).status_code == 401


def test_fichier_trop_lourd_annonce_ou_non(client):
    big = b"%PDF" + b"x" * 200_000
    assert upload(client, data=big).status_code == 413
    assert upload(client, data=iter([big[:90_000], big[90_000:]])).status_code == 413   # sans Content-Length
    assert documents(client) == []


def test_refus_expliques(client):
    r = upload(client, data=b"pas un pdf")
    assert r.status_code == 422 and "PDF" in r.json()["detail"]
    upload(client)
    assert upload(client).status_code == 409


def test_les_imports_comptent_dans_la_limite(client):
    codes = [upload(client, name=f"{i}.pdf", data=pdf(f"{TEXT} {i}")).status_code for i in range(9)]
    assert codes == [202] * 8 + [429]


def test_sans_bibliotheque_les_routes_n_existent_pas():
    with TestClient(create_app(DemoChain)) as client:
        assert client.get("/documents").status_code == 404
        assert client.post("/ask", json={"question": "Q ?", "corpus": "mine"}).status_code == 409


def test_fabrique_par_defaut_lit_le_dossier_et_les_limites(monkeypatch, tmp_path):
    import rag_chain.api.app as app_module

    monkeypatch.setenv("RAG_LIBRARY_DIR", str(tmp_path / "bib"))
    monkeypatch.setenv("RAG_VISUAL_PAGES_PER_DAY", "7")
    monkeypatch.setattr(app_module, "gemini_embeddings", lambda: "emb")
    monkeypatch.setattr(app_module, "visual_llm", lambda: "vision")
    monkeypatch.setattr(app_module, "generation_llm", lambda: "llm")
    library = app_module.default_library()
    assert (tmp_path / "bib").is_dir() and library.settings.visual_pages_per_day == 7
    library.close()


def test_la_lecture_s_arrete_des_que_la_limite_est_depassee():
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    from rag_chain.api.routes.documents import _read_body

    read = []

    async def stream():
        for i in range(100):
            read.append(i)
            yield b"x" * 10

    with pytest.raises(HTTPException):
        asyncio.run(_read_body(SimpleNamespace(headers={}, stream=stream), 25))
    assert read == [0, 1, 2]
