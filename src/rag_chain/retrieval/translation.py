"""Traduction de la question dans la langue de la base de connaissance.

Les embeddings et BM25 comparent mieux une question et des documents écrits dans la même langue
(notebook 04 : sur des PDF anglais, l'hybride passe de 0,61 à 0,85 de MRR quand la question est en anglais).
La langue de la base est détectée une fois, à la construction du retriever ; chaque question est ensuite
traduite dans cette langue (un appel LLM par question, recopiée si elle y est déjà).
"""

import logging
from collections import Counter
from pathlib import PurePosixPath
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

logger = logging.getLogger(__name__)

DETECT_PROMPT = """What is the main language of these document excerpts?
Answer with only the English name of the language (for example: English, French).

{excerpts}"""

TRANSLATE_PROMPT = """Translate the following question into {language}. If it is already in {language}, return it unchanged.
Return only the question, with no explanation.

Question: {question}"""


def _answer(llm: Any, prompt: str) -> str:
    return str(llm.invoke(prompt).text).strip()


def _normalize_language(answer: str) -> str:
    first_line = next((line for line in answer.splitlines() if line.strip()), "")
    return first_line.strip().strip(".:;!\"'` ").title()


def detect_kb_language(chunks: list[Document], llm: Any, sample_chars: int = 800) -> str:
    """Langue majoritaire des documents : un appel LLM par document, sur des extraits du début,
    du milieu et de la fin (la première page seule peut être un titre dans une autre langue).

    À égalité, le premier document rencontré l'emporte. Limite : un corpus vraiment multilingue
    demanderait une recherche par langue.
    """
    if not chunks:
        raise ValueError("Aucun chunk : impossible de détecter la langue de la base")
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        name = PurePosixPath(str(c.metadata.get("source", "")).replace("\\", "/")).name
        by_doc.setdefault(name, []).append(c.page_content)

    languages = []
    for texts in by_doc.values():
        picks = dict.fromkeys([0, len(texts) // 2, len(texts) - 1])   # début, milieu, fin, sans doublon
        excerpts = "\n---\n".join(texts[i][:sample_chars] for i in picks)
        languages.append(_normalize_language(_answer(llm, DETECT_PROMPT.format(excerpts=excerpts))))
    language = Counter(languages).most_common(1)[0][0]
    logger.info("Langue de la base : %s (par document : %s)", language, dict(zip(by_doc, languages)))
    return language


def translate_question(question: str, language: str, llm: Any) -> str:
    """La question traduite en `language`. Réponse vide du LLM : la question d'origine."""
    return _answer(llm, TRANSLATE_PROMPT.format(language=language, question=question)) or question


class TranslatingRetriever(BaseRetriever):
    """Traduit la question dans la langue des documents, puis interroge `retriever`.

    Si la traduction échoue (quota, réseau), on cherche avec la question d'origine plutôt que d'échouer.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: BaseRetriever
    language: str
    llm: Any

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        try:
            translated = translate_question(query, self.language, self.llm)
        except Exception as error:  # noqa: BLE001 - toute panne de traduction est rattrapée
            logger.warning("Traduction impossible, recherche avec la question d'origine : %s", error)
            translated = query
        return self.retriever.invoke(translated, config={"callbacks": run_manager.get_child()})
