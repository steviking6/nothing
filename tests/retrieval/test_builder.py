import dataclasses
from pathlib import Path

import pytest
from langchain_core.vectorstores import VectorStoreRetriever

from rag_chain.config import DEFAULT_RETRIEVAL_SETTINGS
from rag_chain.retrieval import TranslatingRetriever, build_retriever
from rag_chain.retrieval.builder import translation_llm

settings = lambda **kw: dataclasses.replace(DEFAULT_RETRIEVAL_SETTINGS, **kw)

DECK = [
    "Middleware\n15 / 20",
    "Middleware\n- ROS topics publish subscribe\n15 / 20",
    "Version control\n- git branches and merge\n16 / 20",
    "Simulation\n- Gazebo physics engine\n17 / 20",
]

QUESTION_FR = "Comment fusionner des branches ?"
QUESTION_EN = "git branches merge"


def fake_llm(scripted_llm):
    """Détection de langue -> « English » ; traduction -> la question anglaise."""
    return scripted_llm(lambda p: QUESTION_EN if "Translate" in p else "English")


def is_detection(prompt: str) -> bool:
    return "Translate" not in prompt


TRANSLATE = settings(translate_question=True)


def test_par_defaut_aucune_traduction_ni_appel_llm(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", DECK)
    llm = fake_llm(scripted_llm)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=llm)
    assert isinstance(r, VectorStoreRetriever)
    r.invoke(QUESTION_FR)
    assert llm.prompts == []


def test_par_defaut_aucun_llm_de_traduction_n_est_cree(tmp_path, make_pdf, fake_embeddings, monkeypatch):
    # Sans traduction, construire le retriever ne doit pas exiger de modèle de chat (ni de clé).
    import rag_chain.retrieval.builder as builder

    def refuse(*args, **kwargs):
        raise AssertionError("translation_llm ne doit pas être appelé")

    monkeypatch.setattr(builder, "translation_llm", refuse)
    make_pdf(tmp_path / "cours.pdf", DECK)
    build_retriever(tmp_path, embeddings=fake_embeddings)


def test_traduction_activee_question_traduite_dans_la_langue_detectee(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", DECK)
    llm = fake_llm(scripted_llm)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=llm, retrieval=TRANSLATE)
    assert isinstance(r, TranslatingRetriever)
    assert r.language == "English"
    assert isinstance(r.retriever, VectorStoreRetriever)          # dense dessous

    best = r.invoke(QUESTION_FR)[0]
    assert (Path(best.metadata["source"]).name, best.metadata["page"]) == ("cours.pdf", 2)
    translations = [p for p in llm.prompts if not is_detection(p)]
    assert len(translations) == 1 and QUESTION_FR in translations[0] and "English" in translations[0]


def test_la_langue_est_detectee_une_seule_fois(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", DECK)
    llm = fake_llm(scripted_llm)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=llm, retrieval=TRANSLATE)
    r.invoke(QUESTION_FR)
    r.invoke("autre question")
    assert sum(map(is_detection, llm.prompts)) == 1               # 1 document, détecté à la construction


def test_langue_imposee_pas_de_detection(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", DECK)
    llm = fake_llm(scripted_llm)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=llm, retrieval=settings(translate_question=True, kb_language="German"))
    r.invoke(QUESTION_FR)
    assert r.language == "German"
    assert not any(map(is_detection, llm.prompts))
    assert "German" in llm.prompts[0]


def test_traduction_desactivee_aucun_appel_llm(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", DECK)
    llm = fake_llm(scripted_llm)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=llm, retrieval=settings(translate_question=False))
    r.invoke(QUESTION_EN)
    assert not isinstance(r, TranslatingRetriever)
    assert llm.prompts == []


def test_l_hybride_est_aussi_traduit(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    from rag_chain.retrieval import HybridRetriever

    make_pdf(tmp_path / "cours.pdf", DECK)
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=fake_llm(scripted_llm),
                        retrieval=settings(method="hybrid", translate_question=True))
    assert isinstance(r, TranslatingRetriever) and isinstance(r.retriever, HybridRetriever)


def test_renvoie_au_plus_k_chunks(tmp_path, make_pdf, fake_embeddings, scripted_llm):
    make_pdf(tmp_path / "cours.pdf", [f"Slide {i}\n- topic number {i} about robots" for i in range(15)])
    r = build_retriever(tmp_path, embeddings=fake_embeddings, llm=fake_llm(scripted_llm))
    assert len(r.invoke("robots")) == DEFAULT_RETRIEVAL_SETTINGS.k == 10


def test_llm_de_traduction_par_defaut_sans_appel_reseau(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fausse-cle-pour-test")
    llm = translation_llm(settings(llm_model="gemini-3.5-flash-lite"))
    assert llm.model.endswith("gemini-3.5-flash-lite")
