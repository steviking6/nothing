"""Bibliothèque : chaque utilisateur importe, interroge et supprime ses propres PDF.

L'import se fait en arrière-plan : lire les tableaux et les figures d'un long document prend plus longtemps qu'une
requête HTTP. Le PDF est conservé pour montrer au LLM la page d'origine au moment de répondre.
"""

from __future__ import annotations   # la méthode `list` masque le type `list` dans les annotations (Python < 3.14)

import hashlib
import logging
import re
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from rag_chain.config import DEFAULT_LIBRARY_SETTINGS, DEFAULT_VISUAL_SETTINGS, LibrarySettings, VisualSettings
from rag_chain.generation import RAGChain
from rag_chain.indexing.ingest import IngestError, ingest_pdf, open_pdf
from rag_chain.indexing.loaders.structure import PDF_LOCK
from rag_chain.indexing.visuals import render_page
from rag_chain.library.store import DocumentInfo, DocumentStore, DuplicateError, TooManyDocumentsError

logger = logging.getLogger(__name__)

_MAX_NAME_CHARS = 150


class UploadError(ValueError):
    """Import refusé, avec le code HTTP adapté. Le message est destiné à l'utilisateur."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _clean_name(name: str) -> str:
    """Nom sans chemin, ni caractère de contrôle, ni guillemet ou chevron : il est inséré dans le prompt."""
    name = PurePosixPath(name.replace("\\", "/")).name
    name = " ".join(re.sub(r'[<>"]', "", "".join(c if c.isprintable() or c.isspace() else "" for c in name)).split())
    stem, dot, extension = name.rpartition(".")
    if not stem.strip() or extension.lower() != "pdf":
        raise UploadError(422, "Le nom du fichier doit se terminer par .pdf.")
    return f"{stem[:_MAX_NAME_CHARS]}{dot}{extension}"


class LibraryRetriever(BaseRetriever):
    """Passages tirés des documents d'un seul utilisateur."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    search: Callable[[str], list[Document]]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.search(query)


class Library:
    def __init__(
        self,
        directory: str | Path,
        *,
        embeddings: Embeddings,
        llm: Any,
        answer_llm: Any = None,
        settings: LibrarySettings = DEFAULT_LIBRARY_SETTINGS,
        visuals: VisualSettings = DEFAULT_VISUAL_SETTINGS,
        executor: Any = None,
    ):
        """
        Args:
            directory: dossier persistant (base SQLite et PDF). Un seul serveur à la fois doit l'utiliser.
            llm: modèle multimodal qui lit les pages à l'import.
            answer_llm: modèle qui répond aux questions (voir `chain`).
            executor: exécute les imports ; par défaut, deux à la fois en arrière-plan.
        """
        self.settings = settings
        self._visuals = visuals
        self._embeddings = embeddings
        self._llm = llm
        self._answer_llm = answer_llm
        self._files = Path(directory) / "files"
        self._files.mkdir(parents=True, exist_ok=True)
        for leftover in self._files.glob("*.part"):
            leftover.unlink(missing_ok=True)
        self._store = DocumentStore(Path(directory) / "library.sqlite3", settings.embedding_model)
        self._executor = executor or ThreadPoolExecutor(2, thread_name_prefix="import")
        self._jobs: set[Future] = set()

    def _path(self, document_id: str) -> Path:
        return self._files / f"{document_id}.pdf"

    # --- import -----------------------------------------------------------------------------------

    def submit(self, owner: str, name: str, data: bytes) -> DocumentInfo:
        """Vérifie le fichier et lance son import. Suivre l'avancement avec `get`.

        Raises:
            UploadError: fichier refusé ; rien n'est conservé.
        """
        name = _clean_name(name)
        if len(data) > self.settings.max_file_bytes:
            raise UploadError(413, f"Fichier trop lourd : {self.settings.max_file_bytes / 1e6:g} Mo au maximum.")
        temporary = self._files / f"{uuid.uuid4().hex}.part"
        try:
            temporary.write_bytes(data)
            pages = self._page_count(temporary)
            if pages > self.settings.max_pages:
                raise UploadError(422, f"{pages} pages : la limite est de {self.settings.max_pages} par document.")
            try:
                info, replaced = self._store.add(
                    owner, name, hashlib.sha256(data).hexdigest(), pages, self.settings.max_documents)
            except DuplicateError as error:
                raise UploadError(409, f"Document déjà importé sous le nom « {error} » : supprime-le d'abord.") from None
            except TooManyDocumentsError:
                raise UploadError(409, f"Limite de {self.settings.max_documents} documents atteinte.") from None
            temporary.rename(self._path(info.id))
        finally:
            temporary.unlink(missing_ok=True)
        for old in replaced:
            self._path(old).unlink(missing_ok=True)
        job = self._executor.submit(self._import, info.id)
        if isinstance(job, Future):
            self._jobs.add(job)
            job.add_done_callback(self._jobs.discard)
        return info

    @staticmethod
    def _page_count(path: Path) -> int:
        try:
            with PDF_LOCK, open_pdf(path) as doc:
                return len(doc)
        except IngestError as error:
            raise UploadError(422, str(error)) from error

    def _reserve(self, visual_pages: int) -> None:
        if not self._store.reserve(visual_pages, self.settings.visual_pages_per_day):
            raise IngestError("Quota quotidien de lecture des tableaux et des images atteint : réessaie demain.")

    def _import(self, document_id: str) -> None:
        try:
            result = ingest_pdf(self._path(document_id), self._llm, settings=self._visuals, reserve=self._reserve)
            flat = iter(self._embeddings.embed_documents([t for unit in result.units for t in unit.search_texts]))
            self._store.finish(document_id, result, [[next(flat) for _ in unit.search_texts] for unit in result.units])
        except IngestError as error:
            self._store.fail(document_id, str(error))
        except Exception:
            # Le détail reste dans les logs : il peut contenir des informations sensibles.
            logger.exception("Échec de l'import du document %s", document_id)
            self._store.fail(document_id, "L'import a échoué : réessaie plus tard.")

    def wait(self) -> None:
        """Attend la fin des imports en cours."""
        wait(set(self._jobs))

    def close(self) -> None:
        """Abandonne les imports en attente et attend ceux qui ont commencé."""
        self._executor.shutdown(wait=True, cancel_futures=True)

    # --- documents --------------------------------------------------------------------------------

    def list(self, owner: str) -> list[DocumentInfo]:
        return self._store.list(owner)

    def get(self, owner: str, document_id: str) -> DocumentInfo | None:
        return self._store.get(owner, document_id)

    def delete(self, owner: str, document_id: str) -> bool:
        """Supprime le document, son index et son fichier. False s'il n'appartient pas à `owner`."""
        if not self._store.delete(owner, document_id):
            return False
        self._path(document_id).unlink(missing_ok=True)
        return True

    def has_documents(self, owner: str) -> bool:
        return any(info.status == "ready" for info in self._store.list(owner))

    # --- questions --------------------------------------------------------------------------------

    def search(self, owner: str, question: str, k: int | None = None) -> list[Document]:
        return self._store.search(owner, self._embeddings.embed_query(question), k or self.settings.k)

    def page_image(self, owner: str, document_id: str, page: int) -> bytes | None:
        """Image de la page (à partir de 0), ou None si le document n'appartient pas à `owner`."""
        if self._store.get(owner, document_id) is None:
            return None
        with PDF_LOCK, open_pdf(self._path(document_id)) as doc:
            return render_page(doc, page, self._visuals.image_max_side)

    def chain(self, owner: str, llm: Any = None) -> RAGChain:
        """Chaîne RAG limitée aux documents de `owner`."""
        return RAGChain(
            retriever=LibraryRetriever(search=lambda question: self.search(owner, question)),
            llm=llm or self._answer_llm,
            images=lambda doc: self.page_image(owner, doc.metadata["document_id"], doc.metadata["page"]),
        )
