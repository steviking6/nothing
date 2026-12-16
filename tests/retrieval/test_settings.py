import pytest

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS, RetrievalSettings


def test_valeurs_par_defaut():
    s = DEFAULT_RETRIEVAL_SETTINGS
    assert s.k == 10                     # décision de Stevi après le notebook 04 (évalué à k = 5)
    assert s.translate_question is False # LangSmith 2026-12-16 : aucun effet sur le dense (embedding multilingue)
    assert s.kb_language is None         # None = détectée à la construction du retriever
    assert s.candidates >= s.k
    assert s.rrf_constant == 60          # valeur de l'article RRF (Cormack et al., 2009)
    assert s.dense_weight > 0 and s.bm25_weight > 0   # poids utilisés quand method="hybrid"


@pytest.mark.parametrize("kwargs", [
    {"k": 0},
    {"k": 10, "candidates": 5},          # on ne peut pas renvoyer plus que ce qu'on a récupéré
    {"rrf_constant": 0},
    {"dense_weight": -1.0},
    {"bm25_weight": -0.5},
    {"dense_weight": 0.0, "bm25_weight": 0.0},
])
def test_reglages_invalides_refuses(kwargs):
    with pytest.raises(ValueError):
        RetrievalSettings(**kwargs)


def test_reglages_figes():
    with pytest.raises(Exception):
        DEFAULT_RETRIEVAL_SETTINGS.k = 3
