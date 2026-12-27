"""Détection du type de document et du contenu de chaque page (vrais petits PDF, aucun appel réseau)."""

import pymupdf
import pytest

from rag_chain.indexing.loaders.structure import PageStructure, analyze_pages, is_slides

SCREEN, A4, A4_LANDSCAPE = (960, 540), (595, 842), (842, 595)
PARAGRAPH = "Le middleware masque les differences entre les machines du reseau. " * 3


def new_pdf(pages=3, size=A4, *, creator="", draw=None, text=PARAGRAPH):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page(width=size[0], height=size[1])
        if text:
            page.insert_textbox((40, 40, size[0] - 40, 200), f"{text}\npage {i}")
        if draw:
            draw(page, i)
    doc.set_metadata({"creator": creator})
    return doc


def picture(color, size=40):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size))
    pix.set_rect(pix.irect, color)
    return pix.tobytes("png")


def analyze(doc, pages=None):
    return analyze_pages(doc, range(len(doc)) if pages is None else pages)


# --- slides ou document ------------------------------------------------------------------------

@pytest.mark.parametrize("creator", ["LaTeX with Beamer class", "Microsoft® PowerPoint® 2019", "Impress", "Keynote"])
def test_logiciel_de_presentation(creator):
    assert is_slides(new_pdf(size=A4, creator=creator))


@pytest.mark.parametrize("size", [(960, 540), (1024, 768), (1280, 800)])
def test_format_d_ecran_sans_metadonnees(size):
    assert is_slides(new_pdf(size=size))


@pytest.mark.parametrize("size", [A4, A4_LANDSCAPE, (612, 792), (792, 612)])
def test_formats_papier_ne_sont_pas_des_slides(size):
    # Letter paysage (1,29) est proche du 4:3 (1,33) : la tolérance doit les séparer.
    assert not is_slides(new_pdf(size=size, creator="Writer"))


def test_quelques_pages_au_format_ecran_ne_font_pas_des_slides():
    doc = new_pdf(pages=5, size=A4)
    doc.new_page(width=960, height=540)
    assert not is_slides(doc)


def test_etiquettes_repetees_ne_suffisent_pas():
    # Vu sur un rapport public : la couverture et la page de titre portent le même numéro.
    doc = new_pdf(pages=4, size=A4)
    doc.set_page_labels([{"startpage": i, "style": "D", "firstpagenum": n} for i, n in enumerate([1, 1, 2, 3])])
    assert not is_slides(doc)


# --- contenu de chaque page --------------------------------------------------------------------

def test_page_de_texte_sans_visuel():
    assert analyze(new_pdf()) == {i: PageStructure() for i in range(3)}
    assert not PageStructure().visual


def test_page_vide_n_est_pas_un_scan():
    assert analyze(new_pdf(text=""))[0] == PageStructure()


def test_page_scannee():
    doc = new_pdf(pages=2, text="", draw=lambda p, i: p.insert_image(p.rect, stream=picture((i, 9, 9))))
    assert all(s.scanned and s.visual for s in analyze(doc).values())


def test_scan_avec_couche_de_texte_n_est_pas_a_retranscrire():
    doc = new_pdf(pages=1, draw=lambda p, i: p.insert_image(p.rect, stream=picture((1, 9, 9)), overlay=False))
    s = analyze(doc)[0]
    assert not s.scanned and s.figure


def test_petite_image_dans_une_page_vide_n_est_pas_un_scan():
    doc = new_pdf(pages=1, text="", draw=lambda p, i: p.insert_image((0, 0, 300, 300), stream=picture((1, 9, 9))))
    s = analyze(doc)[0]
    assert not s.scanned and s.figure


def test_image_utile_mais_pas_une_icone():
    def draw(page, i):
        side = 300 if i == 0 else 40
        page.insert_image((50, 300, 50 + side, 300 + side), stream=picture((i, 50, 9)))

    assert [s.figure for s in analyze(new_pdf(draw=draw)).values()] == [True, False, False]


def test_logo_repete_ignore_meme_grand():
    logo = picture((200, 0, 0))
    doc = new_pdf(pages=5, draw=lambda p, i: p.insert_image((50, 300, 350, 600), stream=logo))
    assert not any(s.figure for s in analyze(doc).values())


def test_image_reprise_sur_deux_pages_reste_utile():
    same = picture((200, 0, 0))
    doc = new_pdf(pages=2, draw=lambda p, i: p.insert_image((50, 300, 350, 600), stream=same))
    assert all(s.figure for s in analyze(doc).values())


def boxes(page, count, top=300):
    for n in range(count):
        page.draw_rect((50 + 60 * n, top, 95 + 60 * n, top + 90))


def test_schema_vectoriel():
    doc = new_pdf(draw=lambda p, i: boxes(p, 8) if i == 1 else None)
    assert [s.figure for s in analyze(doc).values()] == [False, True, False]


def test_decor_vectoriel_repete_ignore():
    doc = new_pdf(pages=5, draw=lambda p, i: boxes(p, 8))
    assert not any(s.figure for s in analyze(doc).values())


def test_quelques_cadres_ne_font_pas_un_schema():
    doc = new_pdf(draw=lambda p, i: boxes(p, 2) if i == 1 else None)
    assert not analyze(doc)[1].figure


def grid(page, rows=4, cols=3):
    for r in range(rows + 1):
        page.draw_line((50, 300 + 25 * r), (50 + 100 * cols, 300 + 25 * r))
    for c in range(cols + 1):
        page.draw_line((50 + 100 * c, 300), (50 + 100 * c, 300 + 25 * rows))
    for r in range(rows):
        for c in range(cols):
            page.insert_text((55 + 100 * c, 316 + 25 * r), f"v{r}{c}")


def test_tableau_quadrille_n_est_pas_un_schema():
    s = analyze(new_pdf(draw=lambda p, i: grid(p) if i == 0 else None))
    assert s[0].table and not s[0].figure
    assert not s[1].table


def test_un_cadre_d_une_colonne_n_est_pas_un_tableau():
    assert not analyze(new_pdf(pages=1, draw=lambda p, i: grid(p, rows=4, cols=1)))[0].table


@pytest.mark.parametrize("caption", ["Table 2: Results", "Tableau 1. Notes", "TABLE IV: Results"])
def test_legende_de_tableau_sans_quadrillage(caption):
    doc = new_pdf(pages=1, draw=lambda p, i: p.insert_text((50, 400), caption))
    assert analyze(doc)[0].table


@pytest.mark.parametrize("caption", ["Figure 3: Overview", "Fig. 1. Overview"])
def test_legende_de_figure(caption):
    doc = new_pdf(pages=1, draw=lambda p, i: p.insert_text((50, 400), caption))
    assert analyze(doc)[0].figure


def test_une_mention_dans_une_phrase_n_est_pas_une_legende():
    doc = new_pdf(pages=1, draw=lambda p, i: p.insert_text((50, 400), "see Table 2: it lists Figure 3: all"))
    assert not analyze(doc)[0].visual


def test_seules_les_pages_demandees_sont_analysees():
    # Les étapes d'animation retirées ne doivent ni coûter ni fausser le repérage des décors.
    same = picture((200, 0, 0))
    doc = new_pdf(pages=6, draw=lambda p, i: p.insert_image((50, 300, 350, 600), stream=same) if i < 4 else None)
    s = analyze(doc, [3, 4, 5])
    assert list(s) == [3, 4, 5] and s[3].figure


def test_de_grands_cadres_ne_font_pas_un_schema():
    def frames(page):
        page.draw_rect((50, 300, 500, 400))
        page.draw_rect((50, 420, 500, 520))

    assert not analyze(new_pdf(draw=lambda p, i: frames(p) if i == 1 else None))[1].figure


def test_tableaux_d_une_ligne_ou_d_une_colonne_ecartes():
    from types import SimpleNamespace as Fake

    from rag_chain.indexing.loaders.structure import page_tables

    found = [Fake(row_count=r, col_count=c) for r, c in ((2, 2), (1, 5), (9, 1))]
    assert page_tables(Fake(find_tables=lambda: Fake(tables=found))) == found[:1]
