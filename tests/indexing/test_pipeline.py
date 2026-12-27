import dataclasses
from pathlib import Path

import pytest

from rag_chain.config import DEFAULT_INDEXING_SETTINGS
from rag_chain.indexing import build_index

DECK = [
    "Middleware\n15 / 20",
    "Middleware\n- ROS topics publish subscribe\n15 / 20",          # étape finale de l'animation
    "Version control\n- git branches and merge\n16 / 20",
    "Simulation\n- Gazebo physics engine\n17 / 20",
]


def all_chunks(store):
    return store.similarity_search("x", k=1000)


def test_de_bout_en_bout_retrouve_la_bonne_page(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    store = build_index(tmp_path, embeddings=fake_embeddings)
    best = store.similarity_search("git branches merge", k=1)[0]
    assert (Path(best.metadata["source"]).name, best.metadata["page"]) == ("cours.pdf", 2)


def test_les_etapes_intermediaires_ne_sont_pas_indexees(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    pages = sorted(c.metadata["page"] for c in all_chunks(build_index(tmp_path, embeddings=fake_embeddings)))
    assert pages == [1, 2, 3]


def test_les_reglages_sont_pris_en_compte(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    settings = dataclasses.replace(DEFAULT_INDEXING_SETTINGS, drop_overlay_steps=False)
    pages = sorted(c.metadata["page"] for c in all_chunks(build_index(tmp_path, embeddings=fake_embeddings, settings=settings)))
    assert pages == [0, 1, 2, 3]


def test_dossier_sans_pdf_leve_une_erreur_explicite(tmp_path, fake_embeddings):
    with pytest.raises(ValueError):
        build_index(tmp_path, embeddings=fake_embeddings)


def test_build_chunks_sans_embeddings(tmp_path, make_pdf):
    # Ajouté avec le retrieval : BM25 a besoin des chunks, sans passer par l'index dense.
    from rag_chain.indexing import build_chunks

    make_pdf(tmp_path / "cours.pdf", DECK)
    chunks = build_chunks(tmp_path)
    assert sorted(c.metadata["page"] for c in chunks) == [1, 2, 3]
    assert all(Path(c.metadata["source"]).name == "cours.pdf" for c in chunks)


def test_les_pages_exclues_ne_sont_pas_indexees(tmp_path, make_pdf, fake_embeddings):
    make_pdf(tmp_path / "cours.pdf", DECK)
    settings = dataclasses.replace(DEFAULT_INDEXING_SETTINGS, excluded_pages=(("cours.pdf", (3,)),))
    pages = sorted(c.metadata["page"] for c in all_chunks(build_index(tmp_path, embeddings=fake_embeddings, settings=settings)))
    assert pages == [1, 3]
