"""Tableaux HTML : nettoyage, découpage, texte de recherche et contrôle des chiffres."""

import pytest

from rag_chain.indexing.tables import missing_numbers, parse_table, rows_to_html

HTML = """<table class="x" onclick="evil()"><thead><tr><th>Outil</th><th colspan="2">Score</th></tr></thead>
<tbody><tr><td>ROS&nbsp;2</td><td>12.5</td><td>3</td></tr><tr><td>Gazebo &lt;11&gt;</td><td>7</td><td></td></tr></tbody></table>"""


def test_html_reduit_a_la_structure():
    html = parse_table(HTML).to_html()
    assert html == ('<table><tr><th>Outil</th><th colspan="2">Score</th></tr>'
                    "<tr><td>ROS 2</td><td>12.5</td><td>3</td></tr>"
                    "<tr><td>Gazebo &lt;11&gt;</td><td>7</td><td></td></tr></table>")


def test_scripts_et_balises_inconnues_retires():
    html = parse_table("<table><tr><td>a<script>alert(1)</script><b>b</b><br>c</td><td>d</td></tr></table>").to_html()
    assert html == "<table><tr><td>ab c</td><td>d</td></tr></table>"


@pytest.mark.parametrize("html", ["", "pas un tableau", "<table></table>", "<table><tr></tr></table>",
                                  "<table><tr><td> </td></tr></table>"])
def test_tableau_vide_ou_illisible(html):
    assert parse_table(html) is None


def test_balises_fermantes_oubliees():
    assert parse_table("<table><tr><td>a<td>b<tr><td>c<td>d</table>").to_html() == (
        "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>")


@pytest.mark.parametrize("span", ["0", "-2", "abc", "1", "99999"])
def test_fusion_invalide_ou_demesuree(span):
    html = parse_table(f'<table><tr><td colspan="{span}">a</td></tr></table>').to_html()
    assert "99999" not in html and "abc" not in html and "-2" not in html and 'colspan="1"' not in html


def test_petit_tableau_non_decoupe():
    table = parse_table(HTML)
    assert table.split(5000) == [table]


def long_table(rows=60, rowspan_at=None):
    body = "".join(
        f'<tr><td{" rowspan=" + chr(34) + "2" + chr(34) if i == rowspan_at else ""}>ligne{i}</td><td>{i}</td></tr>'
        for i in range(rows))
    return parse_table(f"<table><tr><th>Nom</th><th>Valeur</th></tr>{body}</table>")


def test_grand_tableau_decoupe_par_lignes_avec_l_en_tete():
    parts = long_table().split(600)
    assert len(parts) > 1
    assert all(p.to_html().startswith("<table><tr><th>Nom</th><th>Valeur</th></tr>") for p in parts)
    assert all(len(p.to_html()) <= 600 for p in parts)
    joined = "".join(p.to_html() for p in parts)
    assert [joined.count(f"<td>ligne{i}</td>") for i in range(60)] == [1] * 60   # rien de perdu ni de répété


def test_une_fusion_de_lignes_n_est_jamais_coupee():
    for at in range(19):
        for part in long_table(20, rowspan_at=at).split(300):
            html = part.to_html()
            if "rowspan" in html:
                assert f"<td>ligne{at + 1}</td>" in html


def test_premiere_ligne_sert_d_en_tete_sans_th():
    parts = parse_table("<table><tr><td>Nom</td><td>Note</td></tr>"
                        + "<tr><td>abcdefgh</td><td>1</td></tr>" * 20 + "</table>").split(300)
    assert len(parts) > 1 and all("<td>Nom</td><td>Note</td>" in p.to_html() for p in parts)


def test_texte_de_recherche_colonnes_et_libelles_sans_balises():
    assert parse_table(HTML).search_text() == "Outil | Score\nROS 2 ; Gazebo <11>"


def test_rows_to_html_depuis_pymupdf():
    # PyMuPDF renvoie None pour une cellule couverte par une fusion.
    table = rows_to_html([["Nom", None, "A & B"], ["x\ny", "1", "2"]])
    assert table.to_html() == ("<table><tr><th>Nom</th><th></th><th>A &amp; B</th></tr>"
                               "<tr><td>x y</td><td>1</td><td>2</td></tr></table>")


def test_chiffres_absents_du_texte_de_la_page():
    table = parse_table("<table><tr><td>1 250,50</td><td>$3,000</td><td>42</td><td>2024</td></tr></table>")
    assert missing_numbers(table, "montant 1 250,50 puis $3,000 en 2024") == {"42"}
    assert missing_numbers(table, "1250.50 3000 42 2024") == set()


def test_un_chiffre_modifie_est_detecte():
    table = parse_table("<table><tr><td>28.4</td></tr></table>")
    assert missing_numbers(table, "BLEU 24.8") == {"28.4"}
    assert missing_numbers(table, "BLEU 128.45") == {"28.4"}   # pas une simple sous-chaîne


def test_colonnes_et_lignes_vides_de_pymupdf_retirees():
    table = rows_to_html([["Nom", None, "Note"], [None, "", ""], ["x", "", "1"]])
    assert table.to_html() == "<table><tr><th>Nom</th><th>Note</th></tr><tr><td>x</td><td>1</td></tr></table>"
