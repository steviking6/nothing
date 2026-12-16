"""Fixtures partagées : vrais petits PDF et embeddings factices (aucun appel réseau)."""

import hashlib
import math
import re
from pathlib import Path

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings


def write_pdf(path: Path, pages: list[str], fontsize: float = 11) -> Path:
    """Écrit un PDF dont chaque élément de `pages` est le texte d'une page ("" = page vide)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((50, 60), text, fontsize=fontsize)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def make_pdf():
    return write_pdf


class BagOfWordsEmbeddings(Embeddings):
    """Embedding factice et déterministe : deux textes qui partagent des mots ont des vecteurs proches."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.document_calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def fake_embeddings():
    return BagOfWordsEmbeddings()


class ScriptedLLM:
    """Faux modèle de chat : répond avec `respond(prompt)` et garde les prompts reçus (aucun appel réseau)."""

    def __init__(self, respond):
        self.respond = respond
        self.prompts: list[str] = []

    def invoke(self, prompt, *args, **kwargs):
        from langchain_core.messages import AIMessage

        text = prompt if isinstance(prompt, str) else str(prompt)
        self.prompts.append(text)
        answer = self.respond(text)
        if isinstance(answer, Exception):
            raise answer
        return AIMessage(content=answer)


@pytest.fixture
def scripted_llm():
    return ScriptedLLM


class FakeStructuredLLM:
    """Faux modèle avec `with_structured_output` : renvoie `output` (dict ou fonction des messages) dans le schéma demandé."""

    def __init__(self, output):
        self.output = output
        self.schema = None
        self.calls: list = []

    def with_structured_output(self, schema, **kwargs):
        self.schema = schema
        return self

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        out = self.output(messages) if callable(self.output) else self.output
        if isinstance(out, Exception):
            raise out
        return self.schema(**out) if isinstance(out, dict) else out


@pytest.fixture
def structured_llm():
    return FakeStructuredLLM
