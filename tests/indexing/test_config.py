import dataclasses

import pytest

from rag_chain.config import DEFAULT_INDEXING_SETTINGS, IndexingSettings


def test_valeurs_retenues_dans_les_notebooks():
    s = DEFAULT_INDEXING_SETTINGS
    assert s.chunk_size == 1500
    assert s.chunk_overlap == 200
    assert s.overlay_coverage == 0.95
    assert s.drop_overlay_steps is True
    assert s.embedding_model == "gemini-embedding-001"
    assert s.pdf_glob == "**/*.pdf"
    assert s.excluded_pages == (("Introduction.pdf", (6, 7, 8)),)


def test_les_reglages_sont_immuables():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_INDEXING_SETTINGS.chunk_size = 10


def test_on_peut_surcharger_un_reglage_sans_toucher_aux_autres():
    s = dataclasses.replace(DEFAULT_INDEXING_SETTINGS, chunk_size=800)
    assert s.chunk_size == 800
    assert s.chunk_overlap == 200
    assert isinstance(s, IndexingSettings)


@pytest.mark.parametrize("kwargs", [
    {"chunk_size": 0},
    {"chunk_overlap": -1},
    {"chunk_size": 200, "chunk_overlap": 200},
    {"overlay_coverage": 0.0},
    {"overlay_coverage": 1.5},
    {"excluded_pages": (("cours.pdf", (0,)),)},
])
def test_reglages_incoherents_refuses(kwargs):
    with pytest.raises(ValueError):
        dataclasses.replace(DEFAULT_INDEXING_SETTINGS, **kwargs)
