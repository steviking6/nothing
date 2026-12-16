from langchain_core.documents import Document

from evals.validation import validate_dataset


def page(source, index):
    """Page indexée ; `index` commence à 0, comme dans les métadonnées des loaders."""
    return Document(page_content="...", metadata={"source": f"/data/raw/{source}", "page": index})


# cours.pdf : pages humaines 1, 2 et 5 indexées (3 et 4 = étapes d'animation retirées).
INDEXED = [page("cours.pdf", 0), page("cours.pdf", 1), page("cours.pdf", 4), page("autre.pdf", 0)]


def item(**overrides):
    base = {"question": "Quel simulateur utilise-t-on ?", "reference_answer": "Gazebo",
            "source": "cours.pdf", "pages": [2]}
    return {**base, **overrides}


def test_jeu_valide():
    assert validate_dataset([item(), item(question="Autre ?", pages=[1, 5])], INDEXED) == []


def test_champ_manquant():
    bad = item()
    del bad["reference_answer"]
    errors = validate_dataset([bad], INDEXED)
    assert len(errors) == 1 and "reference_answer" in errors[0]


def test_question_vide():
    assert validate_dataset([item(question="   ")], INDEXED)


def test_source_inconnue():
    errors = validate_dataset([item(source="inconnu.pdf")], INDEXED)
    assert len(errors) == 1 and "inconnu.pdf" in errors[0]


def test_page_hors_document():
    assert validate_dataset([item(pages=[9])], INDEXED)


def test_page_d_animation_retiree_suggere_la_derniere_etape():
    errors = validate_dataset([item(pages=[3])], INDEXED)
    assert len(errors) == 1
    assert "5" in errors[0]          # la page indexée suivante, à annoter à la place


def test_pages_numerotees_a_partir_de_1():
    assert validate_dataset([item(pages=[0])], INDEXED)


def test_pages_doivent_etre_une_liste_non_vide_d_entiers():
    assert validate_dataset([item(pages=[])], INDEXED)
    assert validate_dataset([item(pages=2)], INDEXED)
    assert validate_dataset([item(pages=["2"])], INDEXED)


def test_question_en_double():
    assert validate_dataset([item(), item(question="quel simulateur utilise-t-on ? ")], INDEXED)


def test_l_erreur_indique_la_ligne():
    errors = validate_dataset([item(), item(question="Q2 ?", source="inconnu.pdf")], INDEXED)
    assert errors[0].startswith("ligne 2")


def test_la_suggestion_nomme_la_page_a_annoter():
    # Ajouté après mutation testing : « 5 » apparaît aussi dans le message « dernière page indexée : 5 ».
    errors = validate_dataset([item(pages=[3])], INDEXED)
    assert "annoter la page 5" in errors[0]
