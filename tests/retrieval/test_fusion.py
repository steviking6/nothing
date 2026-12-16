import pytest
from langchain_core.documents import Document

from rag_chain.retrieval.fusion import reciprocal_rank_fusion


def doc(name, page=0):
    return Document(page_content=name, metadata={"source": "cours.pdf", "page": page})


A, B, C, D = doc("a"), doc("b", 1), doc("c", 2), doc("d", 3)
contents = lambda docs: [d.page_content for d in docs]


def test_un_seul_classement_garde_son_ordre():
    assert contents(reciprocal_rank_fusion([[A, B, C]])) == ["a", "b", "c"]


def test_un_chunk_trouve_par_les_deux_methodes_passe_devant():
    # b est 2e des deux côtés : 2/62 > 1/61, il bat a et c qui ne sont premiers que d'un côté.
    fused = reciprocal_rank_fusion([[A, B], [C, B]])
    assert contents(fused)[0] == "b"
    assert set(contents(fused)) == {"a", "b", "c"}


def test_un_meme_chunk_n_apparait_qu_une_fois():
    fused = reciprocal_rank_fusion([[A, B], [doc("b", 1), A]])
    assert sorted(contents(fused)) == ["a", "b"]


def test_meme_texte_sur_deux_pages_differentes_reste_deux_chunks():
    fused = reciprocal_rank_fusion([[doc("x", 1)], [doc("x", 2)]])
    assert sorted(d.metadata["page"] for d in fused) == [1, 2]


def test_un_poids_nul_ignore_le_classement():
    assert contents(reciprocal_rank_fusion([[A, B], [D, C]], weights=[1.0, 0.0])) == ["a", "b"]


def test_les_poids_changent_le_gagnant():
    assert contents(reciprocal_rank_fusion([[A], [D]], weights=[1.0, 2.0]))[0] == "d"


def test_egalite_departagee_par_l_ordre_des_classements():
    # a et c sont tous deux premiers avec le même poids : déterministe, le premier classement gagne.
    assert contents(reciprocal_rank_fusion([[A], [C]])) == ["a", "c"]


def test_constante_rrf():
    # b est 3e des deux côtés, a 1er d'un seul côté.
    rankings = [[A, D, B], [C, doc("e", 4), B]]
    # Constante 60 : 2/63 > 1/61, le consensus gagne.
    assert contents(reciprocal_rank_fusion(rankings))[0] == "b"
    # Constante 0.5 : 1/1.5 > 2/3.5, être 1er pèse plus que le consensus.
    assert contents(reciprocal_rank_fusion(rankings, rrf_constant=0.5))[0] == "a"


def test_classements_vides():
    assert reciprocal_rank_fusion([[], []]) == []


def test_nombre_de_poids_incoherent():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[A], [B]], weights=[1.0])
