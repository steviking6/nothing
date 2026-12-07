from langchain_core.documents import Document

from rag_chain.indexing.loaders.overlays import keep_last_overlay_steps


def page(text: str, n: int, source: str = "deck.pdf") -> Document:
    return Document(page_content=text, metadata={"source": source, "page": n})


def pages_of(docs: list[Document]) -> list[tuple[str, int]]:
    return [(d.metadata["source"], d.metadata["page"]) for d in docs]


def test_garde_seulement_la_derniere_etape_d_une_animation():
    docs = [
        page("Architecture\n- capteurs\n12 / 30", 0),
        page("Architecture\n- capteurs\n- actionneurs\n12 / 30", 1),
        page("Architecture\n- capteurs\n- actionneurs\n- contrôleur\n12 / 30", 2),
        page("Conclusion\n- résumé du cours\n13 / 30", 3),
    ]
    kept, dropped = keep_last_overlay_steps(docs)
    assert pages_of(kept) == [("deck.pdf", 2), ("deck.pdf", 3)]
    assert pages_of(dropped) == [("deck.pdf", 0), ("deck.pdf", 1)]


def test_diapos_differentes_qui_partagent_le_pied_de_page_sont_gardees():
    docs = [
        page("Distributed Architecture Types\nDistributed Systems in Robotics\n19 / 38", 0),
        page("Architectures\nLayered\nPublish-subscribe\nDistributed Systems in Robotics\n20 / 38", 1),
    ]
    kept, dropped = keep_last_overlay_steps(docs)
    assert dropped == []
    assert len(kept) == 2


def test_contenu_remplace_et_non_ajoute_n_est_pas_une_etape():
    docs = [page("Étape A : on lance le simulateur", 0), page("Étape B : on lit les capteurs", 1)]
    _, dropped = keep_last_overlay_steps(docs)
    assert dropped == []


def test_pages_non_consecutives_ou_de_fichiers_differents_ne_sont_pas_comparees():
    texte = "même texte sur les deux pages"
    _, dropped_gap = keep_last_overlay_steps([page(texte, 0), page(texte + " et plus", 2)])
    _, dropped_files = keep_last_overlay_steps([page(texte, 0, "a.pdf"), page(texte + " et plus", 1, "b.pdf")])
    assert dropped_gap == []
    assert dropped_files == []


def test_page_plus_longue_que_la_suivante_est_gardee():
    docs = [page("titre titre contenu contenu détail", 0), page("titre contenu détail", 1)]
    _, dropped = keep_last_overlay_steps(docs)
    assert dropped == []


def test_l_ordre_d_entree_n_a_pas_d_importance():
    docs = [page("a b c d", 1), page("a b", 0)]
    kept, dropped = keep_last_overlay_steps(docs)
    assert pages_of(kept) == [("deck.pdf", 1)]
    assert pages_of(dropped) == [("deck.pdf", 0)]
