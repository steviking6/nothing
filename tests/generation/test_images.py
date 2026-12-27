"""Réponse à partir de l'image d'origine des pages à tableau, à figure ou scannées."""

import dataclasses

import pytest
from langchain_core.documents import Document

from rag_chain.config import DEFAULT_GENERATION_SETTINGS
from rag_chain.generation import generate_answer

OK = {"answer": "Oui.", "citations": [1], "answerable": True}


def doc(page, kind="figure", document_id="d1"):
    return Document(page_content=f"passage {kind} {page}",
                    metadata={"source": "a.pdf", "page": page, "kind": kind, "document_id": document_id})


def ask(structured_llm, docs, images, **kw):
    llm = structured_llm(OK)
    result = generate_answer("Q ?", docs, llm, dataclasses.replace(DEFAULT_GENERATION_SETTINGS, **kw), images=images)
    assert result.answerable
    return llm.calls[0]


@pytest.mark.parametrize("kind", ["figure", "table", "scan"])
def test_image_jointe_et_reliee_au_passage(structured_llm, kind):
    system, human = ask(structured_llm, [doc(0, "text"), doc(4, kind)], lambda d: b"PNG%d" % d.metadata["page"])
    assert [b["type"] for b in human.content] == ["text", "text", "image", "text"]
    assert "passage 2" in human.content[1]["text"]
    assert human.content[-1]["text"] == "Question: Q ?"
    assert "image" in system.content


def test_sans_image_le_message_reste_du_texte(structured_llm):
    system, human = ask(structured_llm, [doc(0, "text")], lambda d: b"PNG")
    assert isinstance(human.content, str)
    assert "image" not in system.content.lower()


def test_une_image_par_page_et_nombre_borne(structured_llm):
    docs = [doc(0, "table"), doc(0, "figure"), doc(1), doc(0, document_id="d2"), doc(3), doc(4)]
    _, human = ask(structured_llm, docs, lambda d: b"PNG", max_images=3)
    assert [b["type"] for b in human.content].count("image") == 3
    labels = [b["text"] for b in human.content[1:-1] if b["type"] == "text"]
    assert "passages 1, 2" in labels[0] and "passage 3" in labels[1] and "passage 4" in labels[2]


@pytest.mark.parametrize("result", [None, RuntimeError("fichier absent")])
def test_image_indisponible_ne_bloque_pas_la_reponse(structured_llm, result):
    def images(d):
        if isinstance(result, Exception):
            raise result
        return result

    _, human = ask(structured_llm, [doc(0)], images)
    assert isinstance(human.content, str)


def test_un_passage_ecarte_par_la_limite_de_contexte_n_a_pas_d_image(structured_llm):
    seen = []
    ask(structured_llm, [doc(0), doc(1)], lambda d: seen.append(d.metadata["page"]), max_context_chars=20)
    assert seen == [0]
