from pathlib import Path

import pytest

from rag_chain.indexing.loaders import load_pdfs

SLIDES = [
    "Architecture\n12 / 30",                                   # étape 1 d'une animation
    "Architecture\n- capteurs\n12 / 30",                       # étape 2
    "Architecture\n- capteurs\n- actionneurs\n12 / 30",        # étape finale
    "Conclusion du cours\n- points clés\n13 / 30",             # autre diapo
]


def names(docs):
    return [(Path(d.metadata["source"]).name, d.metadata["page"]) for d in docs]


def test_une_page_par_document_avec_source_et_page(tmp_path, make_pdf):
    make_pdf(tmp_path / "cours.pdf", ["Première page", "Deuxième page"])
    docs = load_pdfs(tmp_path, drop_overlay_steps=False)
    assert names(docs) == [("cours.pdf", 0), ("cours.pdf", 1)]
    assert "Première page" in docs[0].page_content
    assert Path(docs[0].metadata["source"]).is_absolute() or Path(docs[0].metadata["source"]).exists()


def test_retire_les_etapes_intermediaires_des_animations_par_defaut(tmp_path, make_pdf):
    make_pdf(tmp_path / "deck.pdf", SLIDES)
    docs = load_pdfs(tmp_path)
    assert names(docs) == [("deck.pdf", 2), ("deck.pdf", 3)]  # numéros de page d'origine conservés


def test_dedoublonnage_desactivable(tmp_path, make_pdf):
    make_pdf(tmp_path / "deck.pdf", SLIDES)
    assert len(load_pdfs(tmp_path, drop_overlay_steps=False)) == 4


def test_parcourt_les_sous_dossiers_et_ignore_les_autres_fichiers(tmp_path, make_pdf):
    make_pdf(tmp_path / "a.pdf", ["Texte du fichier A"])
    make_pdf(tmp_path / "sous" / "dossier" / "b.pdf", ["Texte du fichier B"])
    (tmp_path / "notes.txt").write_text("pas un pdf", encoding="utf-8")
    docs = load_pdfs(tmp_path)
    assert sorted(Path(d.metadata["source"]).name for d in docs) == ["a.pdf", "b.pdf"]


def test_ordre_deterministe_par_fichier_puis_par_page(tmp_path, make_pdf):
    make_pdf(tmp_path / "b.pdf", ["B un", "B deux"])
    make_pdf(tmp_path / "a.pdf", ["A un", "A deux"])
    docs = load_pdfs(tmp_path, drop_overlay_steps=False)
    assert names(docs) == [("a.pdf", 0), ("a.pdf", 1), ("b.pdf", 0), ("b.pdf", 1)]


def test_dossier_sans_pdf_renvoie_une_liste_vide(tmp_path):
    assert load_pdfs(tmp_path) == []


def test_dossier_inexistant_leve_une_erreur(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pdfs(tmp_path / "absent")


def test_pdf_corrompu_n_est_pas_ignore_en_silence(tmp_path):
    (tmp_path / "casse.pdf").write_bytes(b"ceci n'est pas un pdf")
    with pytest.raises(Exception):
        load_pdfs(tmp_path)


def test_pages_exclues_en_numerotation_humaine_du_seul_fichier_vise(tmp_path, make_pdf):
    make_pdf(tmp_path / "a.pdf", ["A un", "A deux", "A trois"])
    make_pdf(tmp_path / "b.pdf", ["B un", "B deux"])
    docs = load_pdfs(tmp_path, excluded_pages=(("a.pdf", (2,)),))
    assert names(docs) == [("a.pdf", 0), ("a.pdf", 2), ("b.pdf", 0), ("b.pdf", 1)]


def test_exclure_la_derniere_etape_ne_ramene_pas_les_precedentes(tmp_path, make_pdf):
    make_pdf(tmp_path / "deck.pdf", SLIDES)
    assert names(load_pdfs(tmp_path, excluded_pages=(("deck.pdf", (3,)),))) == [("deck.pdf", 3)]
