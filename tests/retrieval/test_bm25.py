import pytest
from langchain_core.documents import Document

from rag_chain.retrieval.bm25 import BM25Search, tokenize


def chunk(text, page=0, source="cours.pdf"):
    return Document(page_content=text, metadata={"source": source, "page": page})


CHUNKS = [
    chunk("ROS topics use a publish subscribe model", page=0),
    chunk("Git branches and merge requests", page=1),
    chunk("Gazebo is a physics simulator for robots", page=2),
    chunk("Behavior trees: a decorator modifies the return value of its child", page=3),
]


def test_tokenisation_minuscules_sans_accents_ni_ponctuation():
    assert tokenize("Système ROS-2, l'API Gazebo !") == ["systeme", "ros", "2", "l", "api", "gazebo"]


def test_le_mot_rare_exact_remonte_en_premier():
    results = BM25Search(CHUNKS).search("Quel est le rôle de Gazebo ?", k=4)
    assert results[0].metadata["page"] == 2


def test_la_casse_et_les_accents_ne_comptent_pas():
    results = BM25Search([chunk("Le décorateur modifie la valeur"), chunk("autre chose", page=1)]).search("DECORATEUR", k=2)
    assert [d.metadata["page"] for d in results] == [0]


def test_ne_renvoie_que_les_chunks_qui_partagent_un_mot_avec_la_question():
    # Un chunk sans aucun mot commun a un score nul : le renvoyer ajouterait du bruit à la fusion.
    assert BM25Search(CHUNKS).search("photosynthèse chlorophylle", k=4) == []


def test_au_plus_k_resultats():
    assert len(BM25Search(CHUNKS).search("a the of robots git ros", k=2)) <= 2


def test_les_metadonnees_sont_conservees():
    best = BM25Search(CHUNKS).search("git merge", k=1)[0]
    assert best.metadata == {"source": "cours.pdf", "page": 1}
    assert best.page_content == "Git branches and merge requests"


def test_question_vide_ou_sans_mot():
    assert BM25Search(CHUNKS).search("?!", k=3) == []


def test_index_vide_refuse():
    with pytest.raises(ValueError):
        BM25Search([])
