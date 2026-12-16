import dataclasses
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS
from rag_chain.indexing.vectorstores import build_vectorstore
from rag_chain.retrieval import build_retriever, hybrid_retriever


def chunk(text, page):
    return Document(page_content=text, metadata={"source": "cours.pdf", "page": page})


CHUNKS = [
    chunk("ROS topics use a publish subscribe model", 0),
    chunk("Git branches and merge requests", 1),
    chunk("Gazebo is a physics simulator for robots", 2),
    chunk("Behavior trees: a decorator modifies the return value of its child", 3),
]


class FixedVectorStore:
    """Faux index dense : renvoie toujours le même classement et note le k demandé."""

    def __init__(self, ranking: list[Document]):
        self.ranking = ranking
        self.requested_k: list[int] = []

    def similarity_search(self, query: str, k: int = 4, **kwargs) -> list[Document]:
        self.requested_k.append(k)
        return self.ranking[:k]


def settings(**kwargs):
    return dataclasses.replace(DEFAULT_RETRIEVAL_SETTINGS, **kwargs)


pages = lambda docs: [d.metadata["page"] for d in docs]


def test_c_est_un_retriever_langchain():
    r = hybrid_retriever(FixedVectorStore(CHUNKS), CHUNKS)
    assert isinstance(r, BaseRetriever)
    assert isinstance(r.invoke("gazebo"), list)


def test_un_chunk_trouve_seulement_par_bm25_est_renvoye():
    # Le dense ne trouve que la page 0 ; « Gazebo » n'est trouvé que par BM25.
    r = hybrid_retriever(FixedVectorStore([CHUNKS[0]]), CHUNKS)
    assert 2 in pages(r.invoke("Gazebo"))


def test_un_chunk_trouve_seulement_par_le_dense_est_renvoye():
    # Question sans aucun mot commun avec les chunks : BM25 ne trouve rien, le dense si.
    r = hybrid_retriever(FixedVectorStore([CHUNKS[3]]), CHUNKS)
    assert pages(r.invoke("arbre de comportement")) == [3]


def test_le_consensus_des_deux_methodes_passe_en_tete():
    # Dense : 0 puis 1. BM25 sur « git merge » : 1. La page 1 est trouvée des deux côtés.
    r = hybrid_retriever(FixedVectorStore([CHUNKS[0], CHUNKS[1]]), CHUNKS)
    assert pages(r.invoke("git merge"))[0] == 1


def test_renvoie_au_plus_k_chunks():
    r = hybrid_retriever(FixedVectorStore(CHUNKS), CHUNKS, settings(k=2, candidates=4))
    assert len(r.invoke("robots ros git gazebo")) == 2


def test_le_dense_est_interroge_avec_le_nombre_de_candidats():
    store = FixedVectorStore(CHUNKS)
    hybrid_retriever(store, CHUNKS, settings(k=2, candidates=3)).invoke("git")
    assert store.requested_k == [3]


def test_poids_bm25_nul_redonne_le_dense_seul():
    dense_order = [CHUNKS[3], CHUNKS[0], CHUNKS[2]]
    r = hybrid_retriever(FixedVectorStore(dense_order), CHUNKS, settings(bm25_weight=0.0, k=3))
    assert pages(r.invoke("git merge")) == [3, 0, 2]


def test_poids_dense_nul_redonne_bm25_seul():
    r = hybrid_retriever(FixedVectorStore([CHUNKS[3], CHUNKS[0]]), CHUNKS, settings(dense_weight=0.0))
    assert pages(r.invoke("git merge")) == [1]


def test_source_et_page_conservees_pour_citer():
    r = hybrid_retriever(FixedVectorStore(CHUNKS), CHUNKS)
    for d in r.invoke("gazebo robots"):
        assert set(d.metadata) >= {"source", "page"}


def test_avec_un_vrai_index_en_memoire(fake_embeddings):
    store = build_vectorstore(CHUNKS, fake_embeddings)
    assert pages(hybrid_retriever(store, CHUNKS).invoke("gazebo physics simulator"))[0] == 2


DECK = [
    "Middleware\n15 / 20",
    "Middleware\n- ROS topics publish subscribe\n15 / 20",
    "Version control\n- git branches and merge\n16 / 20",
    "Simulation\n- Gazebo physics engine\n17 / 20",
]


def test_build_retriever_de_bout_en_bout(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    best = build_retriever(tmp_path, embeddings=fake_embeddings, retrieval=settings(translate_question=False)).invoke("git branches merge")[0]
    assert (Path(best.metadata["source"]).name, best.metadata["page"]) == ("cours.pdf", 2)


def test_build_retriever_n_indexe_pas_les_etapes_d_animation(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    found = build_retriever(tmp_path, embeddings=fake_embeddings, retrieval=settings(translate_question=False)).invoke("middleware ros topics")
    assert 0 not in pages(found)


def test_un_poids_bm25_plus_fort_fait_passer_bm25_devant():
    # Ajouté après mutation testing : seuls des poids nuls étaient testés, et ce cas est court-circuité
    # avant la fusion. Ici, dense : page 0 en tête ; BM25 (« gazebo ») : page 2 en tête.
    dense = FixedVectorStore([CHUNKS[0], CHUNKS[1]])
    assert pages(hybrid_retriever(dense, CHUNKS, settings(bm25_weight=1.0)).invoke("gazebo"))[0] == 0
    assert pages(hybrid_retriever(dense, CHUNKS, settings(bm25_weight=3.0)).invoke("gazebo"))[0] == 2
