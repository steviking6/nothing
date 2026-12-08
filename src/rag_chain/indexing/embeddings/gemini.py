"""Embeddings retenus dans le notebook 03 : `gemini-embedding-001`, protégés contre le quota.

`GoogleGenerativeAIEmbeddings` ne relance jamais un appel refusé pour quota (erreur 429) :
le SDK Google n'active pas de relance sans `retry_options`, et LangChain ne lui en passe pas.
"""

from collections.abc import Callable
from typing import TypeVar

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from rag_chain.config import DEFAULT_INDEXING_SETTINGS, IndexingSettings

T = TypeVar("T")


def is_rate_limit_error(error: BaseException) -> bool:
    """Vrai si l'erreur signale un quota dépassé (HTTP 429 / RESOURCE_EXHAUSTED)."""
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


class QuotaSafeEmbeddings(Embeddings):
    """Enveloppe un modèle d'embeddings pour tenir dans un quota limité.

    - Relance un appel refusé pour quota, avec une attente exponentielle. Les autres erreurs
      remontent tout de suite.
    - Découpe les documents en lots et ne relance que le lot refusé.
    - Garde en cache les vecteurs déjà calculés : un texte n'est payé qu'une fois. Documents
      et questions ont des caches séparés, car le modèle les embedde avec des tâches différentes
      (RETRIEVAL_DOCUMENT et RETRIEVAL_QUERY chez Gemini).
    """

    def __init__(
        self,
        inner: Embeddings,
        *,
        batch_size: int = DEFAULT_INDEXING_SETTINGS.embedding_batch_size,
        max_attempts: int = 8,
        wait_min: float = 10.0,
        wait_max: float = 60.0,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size doit être strictement positif")
        self.inner = inner
        self.batch_size = batch_size
        self._retrying = dict(
            retry=retry_if_exception(is_rate_limit_error),
            wait=wait_exponential(min=wait_min, max=wait_max),
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        )
        self._documents: dict[str, list[float]] = {}
        self._queries: dict[str, list[float]] = {}

    def _with_retry(self, fn: Callable[..., T], *args) -> T:
        for attempt in Retrying(**self._retrying):
            with attempt:
                return fn(*args)
        raise AssertionError("inatteignable : Retrying relance ou lève l'erreur")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._documents))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            self._documents.update(zip(batch, self._with_retry(self.inner.embed_documents, batch)))
        return [self._documents[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if text not in self._queries:
            self._queries[text] = self._with_retry(self.inner.embed_query, text)
        return self._queries[text]


def gemini_embeddings(settings: IndexingSettings = DEFAULT_INDEXING_SETTINGS) -> QuotaSafeEmbeddings:
    """Embeddings Gemini protégés. La clé est lue dans GOOGLE_API_KEY (ou GEMINI_API_KEY)."""
    inner = GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    return QuotaSafeEmbeddings(inner, batch_size=settings.embedding_batch_size)
