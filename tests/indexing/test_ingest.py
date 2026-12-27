"""Import d'un PDF : pages, lecture des visuels (LLM factice) et unités à indexer."""

import dataclasses
import threading

import pymupdf
import pytest

from rag_chain.config import DEFAULT_VISUAL_SETTINGS
from rag_chain.indexing.ingest import IngestError, ingest_pdf
from rag_chain.indexing.visuals import PageReading

TEXT = "Le middleware masque les differences entre les machines du reseau informatique."
TABLE = "<table><tr><th>Outil</th><th>Score</th></tr><tr><td>ROS</td><td>12</td></tr><tr><td>YARP</td><td>7</td></tr></table>"
EMPTY = {"transcription": "", "tables": [], "figures": []}


def settings(**kw):
    return dataclasses.replace(DEFAULT_VISUAL_SETTINGS, **kw)


def grid(page, values=(("Outil", "Score"), ("ROS", "12"), ("YARP", "7"))):
    for r in range(len(values) + 1):
        page.draw_line((50, 300 + 25 * r), (250, 300 + 25 * r))
    for c in range(3):
        page.draw_line((50 + 100 * c, 300), (50 + 100 * c, 300 + 25 * len(values)))
    for r, row in enumerate(values):
        for c, value in enumerate(row):
            page.insert_text((55 + 100 * c, 316 + 25 * r), value)


def scan(page):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80))
    pix.set_rect(pix.irect, (page.number + 1, 90, 90))
    page.insert_image(page.rect, stream=pix.tobytes("png"))


def figure(page):
    page.insert_text((50, 400), f"Figure {page.number + 1}: architecture")


def write(path, *pages, size=(595, 842)):
    """Chaque page : (texte, fonction de dessin ou None)."""
    doc = pymupdf.open()
    for text, draw in pages:
        page = doc.new_page(width=size[0], height=size[1])
        if text:
            page.insert_text((50, 60), text)
        if draw:
            draw(page)
    doc.save(path)
    return path


def reading(**kw):
    return {**EMPTY, **kw}


def table_reading(html=TABLE, questions=("Quel est le score de ROS ?",)):
    return reading(tables=[{"title": "Scores", "summary": "Scores des outils.", "html": html, "questions": list(questions)}])


def kinds(result):
    return [(u.kind, u.page) for u in result.units]


# --- texte et slides ---------------------------------------------------------------------------

def test_document_texte_sans_appel_au_llm(tmp_path, structured_llm):
    llm = structured_llm(EMPTY)
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, None), (TEXT + " Suite.", None)), llm)
    assert llm.calls == []
    assert (result.kind, result.pages, result.visual_pages, result.warnings) == ("document", 2, 0, ())
    assert kinds(result) == [("text", 0), ("text", 1)]   # aucune page prise pour une étape d'animation
    assert result.units[0].content == TEXT and result.units[0].search_texts == (TEXT,)


def test_slides_les_etapes_d_animation_sont_retirees(tmp_path, structured_llm):
    path = write(tmp_path / "a.pdf", (TEXT, None), (TEXT + " Suite.", None), size=(960, 540))
    result = ingest_pdf(path, structured_llm(EMPTY))
    assert (result.kind, result.pages) == ("slides", 2)
    assert kinds(result) == [("text", 1)]


def test_page_longue_decoupee(tmp_path, structured_llm):
    doc = pymupdf.open()
    doc.new_page().insert_textbox((40, 40, 560, 800), "Un mot apres l'autre. " * 150)
    doc.save(tmp_path / "a.pdf")
    result = ingest_pdf(tmp_path / "a.pdf", structured_llm(EMPTY))
    assert len(result.units) > 1 and all(len(u.content) <= 1500 for u in result.units)


# --- tableaux ----------------------------------------------------------------------------------

def test_tableau_html_pour_repondre_et_resume_pour_chercher(tmp_path, structured_llm):
    llm = structured_llm(table_reading())
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, grid)), llm, settings=settings(questions=True))
    assert kinds(result) == [("text", 0), ("table", 0)]
    table = result.units[1]
    assert table.content == f"Scores\n{TABLE}"
    main, question = table.search_texts
    assert "<" not in main and all(w in main for w in ("Scores des outils.", "Outil | Score", "ROS", "YARP"))
    assert question == "Quel est le score de ROS ?"
    assert result.warnings == ()


def test_questions_desactivables(tmp_path, structured_llm):
    path = write(tmp_path / "a.pdf", (TEXT, grid))
    result = ingest_pdf(path, structured_llm(table_reading()), settings=settings(questions=False))
    assert len(result.units[1].search_texts) == 1


def test_le_llm_recoit_l_image_et_le_texte_de_la_page(tmp_path, structured_llm):
    llm = structured_llm(table_reading())
    ingest_pdf(write(tmp_path / "a.pdf", (TEXT, grid)), llm)
    text, image = llm.calls[0][-1].content
    assert TEXT in text["text"]
    assert image["type"] == "image" and image["mime_type"] == "image/png" and len(image["base64"]) > 100


def test_chiffre_mal_lu_remplace_par_l_extraction_exacte(tmp_path, structured_llm):
    llm = structured_llm(table_reading(TABLE.replace("12", "21")))
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, grid)), llm)
    assert result.units[1].content == f"Scores\n{TABLE}"
    assert result.warnings == ()


def test_chiffre_inverifiable_conserve_avec_avertissement(tmp_path, structured_llm):
    # Deux tableaux lus pour un seul repéré : impossible de savoir lequel remplacer.
    two = table_reading(TABLE.replace("12", "21"))
    two["tables"].append(table_reading()["tables"][0])
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, grid)), structured_llm(two))
    assert "<td>21</td>" in result.units[1].content
    assert len(result.warnings) == 1 and "page 1" in result.warnings[0] and "21" in result.warnings[0]


def test_grand_tableau_en_plusieurs_unites(tmp_path, structured_llm):
    rows = "".join(f"<tr><td>outil {i}</td><td>x</td></tr>" for i in range(100))
    html = f"<table><tr><th>Outil</th><th>Score</th></tr>{rows}</table>"
    path = write(tmp_path / "a.pdf", (TEXT + " " + " ".join(map(str, range(50))), figure))
    result = ingest_pdf(path, structured_llm(table_reading(html)), settings=settings(table_max_chars=1000))
    tables = [u for u in result.units if u.kind == "table"]
    assert len(tables) > 1 and all("<th>Outil</th>" in t.content and t.content.startswith("Scores\n") for t in tables)
    assert sum("outil 99" in t.search_texts[0] for t in tables) == 1


def test_tableau_illisible_ignore(tmp_path, structured_llm):
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, grid)), structured_llm(table_reading("rien")))
    assert kinds(result) == [("text", 0)]


# --- figures et scans --------------------------------------------------------------------------

def test_figure_decrite(tmp_path, structured_llm):
    llm = structured_llm(reading(figures=[
        {"description": "Trois couches reliées par des flèches.", "questions": ["Combien de couches ?"]},
        {"description": "  ", "questions": []}]))
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure)), llm, settings=settings(questions=True))
    assert kinds(result) == [("text", 0), ("figure", 0)]
    assert result.units[1].content == "Trois couches reliées par des flèches."
    assert result.units[1].search_texts == ("Trois couches reliées par des flèches.", "Combien de couches ?")


def test_scan_retranscrit(tmp_path, structured_llm):
    llm = structured_llm(reading(transcription="Texte lu dans le scan."))
    result = ingest_pdf(write(tmp_path / "a.pdf", ("", scan), ("", scan)), llm)
    assert kinds(result) == [("scan", 0), ("scan", 1)]
    assert result.units[0].content == "Texte lu dans le scan."
    assert result.visual_pages == 2


def test_transcription_ignoree_si_la_page_a_deja_son_texte(tmp_path, structured_llm):
    llm = structured_llm(reading(transcription="Texte relu par le LLM."))
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure)), llm)
    assert kinds(result) == [("text", 0)] and "relu" not in result.units[0].content


def test_les_lectures_restent_associees_a_leur_page(tmp_path, structured_llm):
    # Les pages sont lues en parallèle : la première répond en dernier.
    second_done = threading.Event()

    def respond(messages):
        text = messages[-1].content[0]["text"]
        if "Figure 1" in text:
            assert second_done.wait(5)
            return reading(figures=[{"description": "premiere", "questions": []}])
        second_done.set()
        return reading(figures=[{"description": "seconde", "questions": []}])

    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure), (TEXT, figure)), structured_llm(respond))
    assert [(u.page, u.content) for u in result.units if u.kind == "figure"] == [(0, "premiere"), (1, "seconde")]


# --- erreurs -----------------------------------------------------------------------------------

def test_lecture_illisible_signalee(tmp_path, structured_llm):
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure)), structured_llm(None))
    assert kinds(result) == [("text", 0)]
    assert len(result.warnings) == 1 and "page 1" in result.warnings[0]


def test_panne_du_llm_interrompt_l_import(tmp_path, structured_llm):
    with pytest.raises(RuntimeError):
        ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure)), structured_llm(RuntimeError("503")))


@pytest.mark.parametrize("content", [b"", b"pas un pdf"])
def test_fichier_invalide(tmp_path, structured_llm, content):
    (tmp_path / "a.pdf").write_bytes(content)
    with pytest.raises(IngestError):
        ingest_pdf(tmp_path / "a.pdf", structured_llm(EMPTY))


def test_pdf_protege_par_mot_de_passe(tmp_path, structured_llm):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 60), TEXT)
    doc.save(tmp_path / "a.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="secret")
    with pytest.raises(IngestError, match="mot de passe"):
        ingest_pdf(tmp_path / "a.pdf", structured_llm(EMPTY))


def test_document_sans_contenu(tmp_path, structured_llm):
    with pytest.raises(IngestError, match="lisible"):
        ingest_pdf(write(tmp_path / "a.pdf", ("", None)), structured_llm(EMPTY))


def test_trop_de_pages_a_lire_refuse_avant_tout_appel(tmp_path, structured_llm):
    llm = structured_llm(EMPTY)
    path = write(tmp_path / "a.pdf", (TEXT, figure), (TEXT, figure))
    with pytest.raises(IngestError, match="2"):
        ingest_pdf(path, llm, settings=settings(max_visual_pages=1))
    assert llm.calls == []


def test_le_quota_est_demande_avant_tout_appel(tmp_path, structured_llm):
    llm, asked = structured_llm(EMPTY), []

    def reserve(count):
        asked.append(count)
        raise IngestError("quota")

    with pytest.raises(IngestError, match="quota"):
        ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure), (TEXT, None)), llm, reserve=reserve)
    assert asked == [1] and llm.calls == []


def test_page_geante_rendue_a_taille_bornee(tmp_path):
    from rag_chain.indexing.visuals import render_page

    doc = pymupdf.open()
    doc.new_page(width=14000, height=7000)
    pix = pymupdf.Pixmap(render_page(doc, 0, max_side=1600))
    assert (pix.width, pix.height) == (1600, 800)


def test_schema_de_lecture_tolere_les_champs_absents():
    assert PageReading() == PageReading(transcription="", tables=[], figures=[])


# --- refus du modèle (vu en réel : Gemini rend une sortie vide pour « RECITATION ») --------------

def refuses(times, then):
    from langchain_core.exceptions import OutputParserException

    calls = []

    def respond(messages):
        calls.append(messages)
        return OutputParserException("Invalid json output: ") if len(calls) <= times else then

    return respond


def test_page_que_le_modele_refuse_de_recopier_est_reformulee(tmp_path, structured_llm):
    llm = structured_llm(refuses(1, reading(transcription="Le texte, reformulé.")))
    result = ingest_pdf(write(tmp_path / "a.pdf", ("", scan)), llm)
    assert [(u.kind, u.content) for u in result.units] == [("scan", "Le texte, reformulé.")]
    first, second = (str(messages[0].content) for messages in llm.calls)
    assert "own words" in second and "own words" not in first
    assert len(result.warnings) == 1 and "page 1" in result.warnings[0] and "reformulée" in result.warnings[0]


def test_une_page_refusee_deux_fois_ne_bloque_pas_le_document(tmp_path, structured_llm):
    result = ingest_pdf(write(tmp_path / "a.pdf", (TEXT, figure), (TEXT, None)), structured_llm(refuses(9, None)))
    assert kinds(result) == [("text", 0), ("text", 1)]
    assert len(result.warnings) == 1 and "non lus" in result.warnings[0]


def test_les_questions_ne_sont_demandees_que_si_elles_servent(tmp_path, structured_llm):
    path = write(tmp_path / "a.pdf", (TEXT, figure))
    prompts = []
    for questions in (False, True):
        llm = structured_llm(EMPTY)
        ingest_pdf(path, llm, settings=settings(questions=questions))
        prompts.append(llm.calls[0][0].content)
    assert "short questions" not in prompts[0] and "short questions" in prompts[1]


def test_questions_desactivees_par_defaut():
    # Mesuré sur 28 questions visuelles : aucun gain (25 bonnes réponses, contre 26 sans elles).
    assert DEFAULT_VISUAL_SETTINGS.questions is False
