import dataclasses
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS, RetrievalSettings
from rag_chain.indexing.vectorstores import build_vectorstore
from rag_chain.retrieval import HybridRetriever, build_retriever, dense_retriever


def chunk(text, page):
    return Document(page_content=text, metadata={"source": "cours.pdf", "page": page})


CHUNKS = [
    chunk("ROS topics use a publish subscribe model", 0),
    chunk("Git branches and merge requests", 1),
    chunk("Gazebo is a physics simulator for robots", 2),
    chunk("Behavior trees: a decorator modifies the return value of its child", 3),
    chunk("Docker containers package robot software", 4),
    chunk("UML class diagrams describe the structure", 5),
]

pages = lambda docs: [d.metadata["page"] for d in docs]
settings = lambda **kw: dataclasses.replace(DEFAULT_RETRIEVAL_SETTINGS, **kw)


# --- Réglages ---------------------------------------------------------------

def test_le_retriever_par_defaut_est_le_dense():
    # Décision du notebook 04 : le dense simple bat MMR, l'hybride et le multi-query.
    assert DEFAULT_RETRIEVAL_SETTINGS.method == "dense"


def test_methode_inconnue_refusee():
    with pytest.raises(ValueError):
        RetrievalSettings(method="bm25")


# --- dense_retriever -------------------------------------------------------

def test_dense_est_un_retriever_langchain(fake_embeddings):
    r = dense_retriever(build_vectorstore(CHUNKS, fake_embeddings))
    assert isinstance(r, BaseRetriever)


def test_dense_classe_par_similarite(fake_embeddings):
    r = dense_retriever(build_vectorstore(CHUNKS, fake_embeddings))
    assert pages(r.invoke("gazebo physics simulator"))[0] == 2


def test_dense_renvoie_k_chunks(fake_embeddings):
    store = build_vectorstore(CHUNKS, fake_embeddings)
    # 6 chunks seulement : avec k = 10 par défaut, on ne peut pas en renvoyer plus de 6.
    assert len(dense_retriever(store).invoke("robot")) == min(DEFAULT_RETRIEVAL_SETTINGS.k, len(CHUNKS))
    assert len(dense_retriever(store, settings(k=2)).invoke("robot")) == 2


def test_dense_garde_source_et_page_pour_citer(fake_embeddings):
    for d in dense_retriever(build_vectorstore(CHUNKS, fake_embeddings)).invoke("git merge"):
        assert set(d.metadata) >= {"source", "page"}


def test_dense_ignore_les_reglages_de_l_hybride(fake_embeddings):
    # Les poids BM25 / RRF ne concernent que l'hybride : ils ne changent rien au dense.
    store = build_vectorstore(CHUNKS, fake_embeddings)
    a = dense_retriever(store).invoke("docker containers")
    b = dense_retriever(store, settings(bm25_weight=5.0, rrf_constant=1)).invoke("docker containers")
    assert pages(a) == pages(b)


# --- build_retriever --------------------------------------------------------

DECK = [
    "Middleware\n15 / 20",
    "Middleware\n- ROS topics publish subscribe\n15 / 20",
    "Version control\n- git branches and merge\n16 / 20",
    "Simulation\n- Gazebo physics engine\n17 / 20",
]


def test_build_retriever_renvoie_le_dense_par_defaut(tmp_path, make_pdf, fake_embeddings, monkeypatch):
    # Le dense ne doit pas payer la construction de l'index BM25.
    import rag_chain.retrieval.builder as builder

    monkeypatch.setattr(builder, "hybrid_retriever", lambda *a, **k: pytest.fail("index BM25 construit pour rien"))
    make_pdf(tmp_path / "cours.pdf", DECK)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, retrieval=settings(translate_question=False))
    assert not isinstance(r, HybridRetriever)
    best = r.invoke("git branches merge")[0]
    assert (Path(best.metadata["source"]).name, best.metadata["page"]) == ("cours.pdf", 2)


def test_build_retriever_hybride_sur_demande(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, retrieval=settings(method="hybrid", translate_question=False))
    assert isinstance(r, HybridRetriever)


def test_dense_ne_retire_pas_les_chunks_proches_entre_eux(fake_embeddings):
    # Ajouté après mutation testing : rien ne distinguait le dense du MMR, rejeté au notebook 04.
    # Deux chunks au même texte sont tous deux les plus proches : le dense les renvoie, MMR écarterait le second.
    # La question ressemble aux jumeaux (0,87) plus qu'au 3e chunk (0,35), qui ne partage rien avec eux :
    # MMR préférerait ce 3e chunk au 2e jumeau (0,5 × 0,35 > 0,5 × 0,87 − 0,5 × 1).
    twins = [chunk("gazebo physics simulator", 0), chunk("gazebo physics simulator", 1), chunk("robots docker", 2)]
    found = dense_retriever(build_vectorstore(twins, fake_embeddings), settings(k=2)).invoke("gazebo physics simulator robots")
    assert sorted(pages(found)) == [0, 1]
