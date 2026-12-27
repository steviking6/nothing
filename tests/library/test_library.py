"""Bibliothèque de PDF par utilisateur : import, isolation, persistance (LLM et embeddings factices)."""

import dataclasses

import pymupdf
import pytest

from rag_chain.config import DEFAULT_LIBRARY_SETTINGS, DEFAULT_VISUAL_SETTINGS
from rag_chain.indexing.visuals import PageReading
from rag_chain.library import Library, UploadError

READING = PageReading(figures=[{"description": "Un schema de trois couches.", "questions": ["Combien de niveaux ?"]}])


class SyncExecutor:
    """Exécute l'import tout de suite, ou le garde en attente (`paused`)."""

    def __init__(self, paused=False):
        self.paused, self.jobs = paused, []

    def submit(self, fn, *args):
        self.jobs.append((fn, args))
        if not self.paused:
            self.run()

    def run(self):
        while self.jobs:
            fn, args = self.jobs.pop(0)
            fn(*args)

    def shutdown(self, **kwargs):
        pass


def pdf(*pages, figure=False):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 60), text)
        if figure:
            page.insert_text((50, 400), "Figure 1: architecture")
    return doc.tobytes()


GIT = "Git garde l'historique des versions du code source dans un depot partage."
SIMU = "Gazebo simule la physique des robots avant les essais sur le materiel reel."


@pytest.fixture
def make(tmp_path, fake_embeddings, structured_llm):
    def build(*, llm=None, executor=None, embeddings=None, questions=True, **limits):
        return Library(
            tmp_path / "library",
            embeddings=embeddings or fake_embeddings,
            llm=llm or structured_llm(READING),
            settings=dataclasses.replace(DEFAULT_LIBRARY_SETTINGS, **limits),
            visuals=dataclasses.replace(DEFAULT_VISUAL_SETTINGS, questions=questions),
            executor=executor or SyncExecutor(),
        )

    return build


def found(library, owner, question, k=10):
    return [(d.metadata["source"], d.metadata["page"], d.metadata["kind"]) for d in library.search(owner, question, k)]


# --- import ------------------------------------------------------------------------------------

def test_import_puis_recherche(make):
    library = make()
    info = library.submit("alice", "git.pdf", pdf(GIT, SIMU))
    assert info.status == "processing"
    done = library.get("alice", info.id)
    assert (done.name, done.status, done.kind, done.pages, done.visual_pages) == ("git.pdf", "ready", "document", 2, 0)
    assert found(library, "alice", "historique des versions du code", 1) == [("git.pdf", 0, "text")]
    assert library.search("alice", "historique des versions", 1)[0].page_content == GIT


def test_une_question_generee_mene_a_la_figure_sans_doublon(make):
    library = make()
    library.submit("alice", "a.pdf", pdf(GIT, figure=True))
    docs = library.search("alice", "Combien de niveaux ?", 10)
    assert [d.metadata["kind"] for d in docs] == ["figure", "text"]
    assert docs[0].page_content == "Un schema de trois couches."


def test_echec_de_l_import_signale_sans_detail_interne(make, structured_llm):
    library = make(llm=structured_llm(RuntimeError("403 API key AQ.secret")))
    info = library.submit("alice", "a.pdf", pdf(GIT, figure=True))
    failed = library.get("alice", info.id)
    assert failed.status == "failed" and "secret" not in failed.error
    assert found(library, "alice", GIT) == []


def test_panne_des_embeddings_ne_laisse_rien_de_partiel(make, fake_embeddings):
    class Broken(type(fake_embeddings)):
        def embed_documents(self, texts):
            raise RuntimeError("429")

    library = make(embeddings=Broken())
    info = library.submit("alice", "a.pdf", pdf(GIT))
    assert library.get("alice", info.id).status == "failed"


def test_un_pdf_sans_contenu_explique_pourquoi(make):
    library = make()
    info = library.submit("alice", "vide.pdf", pdf(""))
    assert "lisible" in library.get("alice", info.id).error


# --- isolation entre utilisateurs --------------------------------------------------------------

def test_chacun_ne_voit_que_ses_documents(make):
    library = make()
    a = library.submit("alice", "a.pdf", pdf(GIT))
    b = library.submit("bob", "b.pdf", pdf(GIT))
    assert [d.id for d in library.list("alice")] == [a.id]
    assert {s for s, *_ in found(library, "alice", GIT)} == {"a.pdf"}
    assert library.get("alice", b.id) is None
    assert library.delete("alice", b.id) is False
    assert library.get("bob", b.id).status == "ready"


def test_l_image_d_une_page_n_est_rendue_qu_a_son_proprietaire(make):
    library = make()
    info = library.submit("alice", "a.pdf", pdf(GIT))
    assert library.page_image("alice", info.id, 0).startswith(b"\x89PNG")
    assert library.page_image("bob", info.id, 0) is None


# --- suppression et persistance ----------------------------------------------------------------

def test_suppression_complete(make, tmp_path):
    library = make()
    info = library.submit("alice", "a.pdf", pdf(GIT))
    assert library.delete("alice", info.id) is True
    assert library.list("alice") == [] and found(library, "alice", GIT) == []
    assert list(tmp_path.rglob("*.pdf")) == []
    assert GIT.encode() not in b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_suppression_pendant_l_import(make, tmp_path):
    executor = SyncExecutor(paused=True)
    library = make(executor=executor)
    info = library.submit("alice", "a.pdf", pdf(GIT))
    assert library.delete("alice", info.id)
    executor.run()
    assert library.list("alice") == [] and list(tmp_path.rglob("*.pdf")) == []


def test_les_documents_survivent_au_redemarrage_sans_recalcul(make, fake_embeddings):
    make().submit("alice", "a.pdf", pdf(GIT))
    calls = len(fake_embeddings.document_calls)
    assert found(make(), "alice", GIT) == [("a.pdf", 0, "text")]
    assert len(fake_embeddings.document_calls) == calls


def test_import_interrompu_par_un_redemarrage(make):
    info = make(executor=SyncExecutor(paused=True)).submit("alice", "a.pdf", pdf(GIT))
    restarted = make().get("alice", info.id)
    assert restarted.status == "failed" and "interrompu" in restarted.error


def test_changement_de_modele_d_embeddings(make):
    # Des vecteurs de deux modèles ne sont pas comparables.
    info = make().submit("alice", "a.pdf", pdf(GIT))
    library = make(embedding_model="autre-modele")
    assert library.get("alice", info.id).status == "failed" and found(library, "alice", GIT) == []


# --- refus -------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, data, code", [
    ("a.pdf", b"pas un pdf", 422),
    ("a.pdf", b"", 422),
    ("a.txt", None, 422),
    ("", None, 422),
])
def test_fichier_refuse(make, tmp_path, name, data, code):
    library = make()
    with pytest.raises(UploadError) as error:
        library.submit("alice", name, pdf(GIT) if data is None else data)
    assert error.value.status_code == code
    assert library.list("alice") == [] and not [p for p in tmp_path.rglob("*") if p.suffix in (".pdf", ".part")]


def test_trop_de_pages(make):
    with pytest.raises(UploadError) as error:
        make(max_pages=1).submit("alice", "a.pdf", pdf(GIT, SIMU))
    assert error.value.status_code == 422


def test_fichier_trop_lourd(make):
    with pytest.raises(UploadError) as error:
        make(max_file_bytes=10).submit("alice", "a.pdf", pdf(GIT))
    assert error.value.status_code == 413


def test_trop_de_documents_par_utilisateur(make):
    library = make(max_documents=1)
    library.submit("alice", "a.pdf", pdf(GIT))
    with pytest.raises(UploadError) as error:
        library.submit("alice", "b.pdf", pdf(SIMU))
    assert error.value.status_code == 409
    library.submit("bob", "b.pdf", pdf(SIMU))


def test_doublon_de_nom_ou_de_contenu(make):
    library = make()
    content = pdf(GIT)
    library.submit("alice", "a.pdf", content)
    for name, data in (("a.pdf", pdf(SIMU)), ("copie.pdf", content)):
        with pytest.raises(UploadError) as error:
            library.submit("alice", name, data)
        assert error.value.status_code == 409
    library.submit("bob", "a.pdf", content)


def test_un_import_echoue_peut_etre_relance(make, structured_llm):
    content = pdf(GIT, figure=True)
    make(llm=structured_llm(RuntimeError("503"))).submit("alice", "a.pdf", content)
    library = make()
    library.submit("alice", "a.pdf", content)
    assert [d.status for d in library.list("alice")] == ["ready"]


def test_quota_de_pages_lues_par_jour_partage_et_conserve(make, structured_llm):
    make(visual_pages_per_day=3).submit("alice", "a.pdf", pdf(GIT, SIMU, figure=True))
    llm = structured_llm(READING)
    library = make(visual_pages_per_day=3, llm=llm)   # redémarrage : le quota n'est pas remis à zéro
    info = library.submit("bob", "b.pdf", pdf(SIMU, GIT, figure=True))
    assert "quota" in library.get("bob", info.id).error.lower() and llm.calls == []
    library.submit("bob", "c.pdf", pdf(SIMU, figure=True))
    assert [d.status for d in library.list("bob")] == ["failed", "ready"]


def test_supprimer_un_document_ne_rend_pas_le_quota(make):
    library = make(visual_pages_per_day=1)
    library.delete("alice", library.submit("alice", "a.pdf", pdf(GIT, figure=True)).id)
    info = library.submit("alice", "b.pdf", pdf(SIMU, figure=True))
    assert library.get("alice", info.id).status == "failed"


@pytest.mark.parametrize("name, clean", [
    ("../../etc/x.pdf", "x.pdf"), ("C:\\docs\\x.pdf", "x.pdf"), ('x"><y>.pdf', "xy.pdf"), ("a\n b\x00.PDF", "a b.PDF"),
])
def test_nom_de_fichier_nettoye(make, name, clean):
    # Le nom est inséré dans le prompt et dans les citations.
    library = make()
    assert library.get("alice", library.submit("alice", name, pdf(GIT)).id).name == clean


# --- retriever ---------------------------------------------------------------------------------

def test_retriever_branche_sur_la_chaine(make, structured_llm):
    library = make()
    library.submit("alice", "a.pdf", pdf(GIT, figure=True))
    llm = structured_llm({"answer": "Trois.", "citations": [1], "answerable": True})
    answer = library.chain("alice", llm).invoke("Combien de niveaux ?")
    assert [str(c) for c in answer.citations] == ["a.pdf p. 1"]
    assert [b["type"] for b in llm.calls[0][-1].content].count("image") == 1


def test_has_documents(make):
    library = make()
    assert not library.has_documents("alice")
    library.submit("alice", "a.pdf", pdf(GIT))
    assert library.has_documents("alice") and not library.has_documents("bob")


def test_un_import_echoue_ou_en_cours_ne_compte_pas_comme_document_pret(make, structured_llm):
    library = make(llm=structured_llm(RuntimeError("503")))
    library.submit("alice", "a.pdf", pdf(GIT, figure=True))
    paused = make(executor=SyncExecutor(paused=True))
    paused.submit("bob", "b.pdf", pdf(GIT))
    assert not paused.has_documents("alice") and not paused.has_documents("bob")


def test_terminer_un_document_supprime_est_sans_effet(tmp_path):
    from rag_chain.indexing.ingest import IngestResult, Unit
    from rag_chain.library.store import DocumentStore

    store = DocumentStore(tmp_path / "a.sqlite3", "modele")
    store.finish("inconnu", IngestResult("document", 1, 0, "", (Unit(0, "text", "a", ("a",)),), ()), [[[1.0]]])
    assert store.search("alice", [1.0], 5) == []
