import pytest
from langchain_core.documents import Document

from rag_chain.indexing.splitters import recursive_splitter


def page(text: str, n: int = 0, source: str = "/data/cours.pdf") -> Document:
    return Document(page_content=text, metadata={"source": source, "page": n})


LONG_TEXT = "\n".join(f"Ligne {i:03d} : contenu unique de la diapositive numéro {i}." for i in range(80))


def test_une_page_courte_reste_un_seul_chunk_identique():
    p = page("Titre de la diapo\n- point A\n- point B")
    chunks = recursive_splitter()([p])
    assert len(chunks) == 1
    assert chunks[0].page_content == p.page_content


def test_une_page_longue_est_coupee_sans_depasser_la_taille():
    assert len(LONG_TEXT) > 1500
    chunks = recursive_splitter()([page(LONG_TEXT)])
    assert len(chunks) >= 2
    assert all(len(c.page_content) <= 1500 for c in chunks)


def test_chunks_consecutifs_se_chevauchent():
    chunks = recursive_splitter(chunk_size=300, chunk_overlap=100)([page(LONG_TEXT)])
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.page_content.splitlines()) & set(b.page_content.splitlines())


def test_metadonnees_source_et_page_conservees_et_aucun_chunk_a_cheval_sur_deux_pages():
    pages = [page(LONG_TEXT, 0), page("Courte page deux", 1), page(LONG_TEXT.upper(), 2, "/data/autre.pdf")]
    chunks = recursive_splitter(chunk_size=500, chunk_overlap=50)(pages)
    by_key = {(p.metadata["source"], p.metadata["page"]): p.page_content for p in pages}
    for c in chunks:
        assert c.page_content in by_key[(c.metadata["source"], c.metadata["page"])]


def test_aucun_chunk_vide():
    chunks = recursive_splitter()([page(""), page("   \n\n  "), page("Du vrai texte")])
    assert [c.page_content for c in chunks] == ["Du vrai texte"]


def test_l_entree_n_est_pas_modifiee():
    p = page(LONG_TEXT)
    recursive_splitter()([p])
    assert p.page_content == LONG_TEXT and p.metadata == {"source": "/data/cours.pdf", "page": 0}


def test_overlap_superieur_ou_egal_a_la_taille_refuse():
    with pytest.raises(ValueError):
        recursive_splitter(chunk_size=200, chunk_overlap=200)
