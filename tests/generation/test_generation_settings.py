import pytest

from rag_chain.config import DEFAULT_GENERATION_SETTINGS, GenerationSettings
from rag_chain.generation import generation_llm


def test_valeurs_par_defaut():
    s = DEFAULT_GENERATION_SETTINGS
    assert s.model
    assert s.temperature == 0.0            # réponses aussi stables que possible
    assert s.max_context_chars >= 10 * 1500   # 10 chunks de 1500 caractères (k et chunk_size retenus)
    assert s.max_question_chars > 0
    assert s.no_answer


@pytest.mark.parametrize("kwargs", [
    {"temperature": -0.1},
    {"temperature": 2.5},
    {"max_context_chars": 0},
    {"max_question_chars": 0},
    {"no_answer": "  "},
    {"model": ""},
])
def test_reglages_invalides_refuses(kwargs):
    with pytest.raises(ValueError):
        GenerationSettings(**kwargs)


def test_llm_par_defaut_sans_appel_reseau(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fausse-cle-pour-test")
    llm = generation_llm(GenerationSettings(model="gemini-3.8-flash", temperature=0.3))
    assert llm.model.endswith("gemini-3.8-flash")
    assert llm.temperature == 0.3
