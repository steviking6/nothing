"""Stockage persistant des PDF importés : documents, unités et vecteurs, dans un fichier SQLite.

Chaque lecture filtre sur le propriétaire. La recherche compare la question à tous les vecteurs du propriétaire :
suffisant avec 20 documents par utilisateur ; au-delà, une base vectorielle serait nécessaire.
"""

from __future__ import annotations   # la méthode `list` masque le type `list` dans les annotations (Python < 3.14)

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from rag_chain.indexing.ingest import IngestResult

DAY = 86_400

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL,
    status TEXT NOT NULL, error TEXT, kind TEXT, pages INTEGER NOT NULL, visual_pages INTEGER NOT NULL DEFAULT 0,
    warnings TEXT NOT NULL DEFAULT '[]', date TEXT NOT NULL DEFAULT '', embedding_model TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_owner ON documents(owner);
CREATE TABLE IF NOT EXISTS units (
    id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS units_document ON units(document_id);
CREATE TABLE IF NOT EXISTS vectors (
    unit_id INTEGER NOT NULL REFERENCES units(id) ON DELETE CASCADE, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS vectors_unit ON vectors(unit_id);
CREATE TABLE IF NOT EXISTS usage (at REAL NOT NULL, visual_pages INTEGER NOT NULL);
"""


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    name: str
    status: str               # "processing", "ready" ou "failed"
    error: str | None
    kind: str | None          # "slides" ou "document"
    pages: int
    visual_pages: int
    warnings: tuple[str, ...]


_INFO = "id, name, status, error, kind, pages, visual_pages, warnings"


def _info(row: tuple) -> DocumentInfo:
    return DocumentInfo(*row[:-1], warnings=tuple(json.loads(row[-1])))


class DuplicateError(ValueError):
    pass


class TooManyDocumentsError(ValueError):
    pass


def _normalized(vector: Sequence[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    return array / (np.linalg.norm(array) or 1.0)


class DocumentStore:
    def __init__(self, path: str | Path, embedding_model: str):
        self._path = str(path)
        self._embedding_model = embedding_model
        with self._transaction() as db:
            db.executescript(_SCHEMA)
        with self._transaction() as db:
            self._fail(db, "status = 'processing'", (), "Import interrompu par un redémarrage : relance-le.")
            self._fail(db, "status = 'ready' AND embedding_model != ?", (embedding_model,),
                       "Le modèle de recherche a changé : importe à nouveau ce document.")

    @contextmanager
    def _transaction(self, write: bool = True) -> Iterator[sqlite3.Connection]:
        """Une connexion par opération : les imports et les requêtes tournent dans des threads différents.
        Les lectures ne prennent pas le verrou d'écriture, et peuvent donc se faire en parallèle."""
        db = sqlite3.connect(self._path, timeout=30, isolation_level=None)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")   # un document supprimé ne reste pas dans le fichier
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
            if db.in_transaction:   # `executescript` valide lui-même la transaction
                db.execute("COMMIT")
        finally:
            db.close()

    @staticmethod
    def _fail(db: sqlite3.Connection, where: str, params: tuple, error: str) -> None:
        db.execute(f"DELETE FROM units WHERE document_id IN (SELECT id FROM documents WHERE {where})", params)
        db.execute(f"UPDATE documents SET status = 'failed', error = ? WHERE {where}", (error, *params))

    def add(self, owner: str, name: str, sha256: str, pages: int, max_documents: int) -> tuple[DocumentInfo, list[str]]:
        """Enregistre un import en cours. Remplace un import échoué du même fichier.

        Returns:
            Le document, et les identifiants des imports échoués qu'il remplace.
        """
        with self._transaction() as db:
            same = db.execute("SELECT id, status, name FROM documents WHERE owner = ? AND (name = ? OR sha256 = ?)",
                              (owner, name, sha256)).fetchall()
            for _, status, existing in same:
                if status != "failed":
                    raise DuplicateError(existing)
            replaced = [row[0] for row in same]
            db.executemany("DELETE FROM documents WHERE id = ?", [(i,) for i in replaced])
            [count] = db.execute("SELECT COUNT(*) FROM documents WHERE owner = ?", (owner,)).fetchone()
            if count >= max_documents:
                raise TooManyDocumentsError
            document_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO documents (id, owner, name, sha256, status, pages, embedding_model, created) "
                "VALUES (?, ?, ?, ?, 'processing', ?, ?, ?)",
                (document_id, owner, name, sha256, pages, self._embedding_model, time.time()))
            row = db.execute(f"SELECT {_INFO} FROM documents WHERE id = ?", (document_id,)).fetchone()
        return _info(row), replaced

    def finish(self, document_id: str, result: IngestResult, vectors: Sequence[Sequence[Sequence[float]]]) -> None:
        """Enregistre toutes les unités d'un coup (`vectors[i]` : ceux de l'unité i). Sans effet si le document a été
        supprimé pendant l'import."""
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE documents SET status = 'ready', kind = ?, visual_pages = ?, warnings = ?, date = ? WHERE id = ?",
                (result.kind, result.visual_pages, json.dumps(result.warnings, ensure_ascii=False), result.date, document_id))
            if not updated.rowcount:
                return
            for unit, unit_vectors in zip(result.units, vectors, strict=True):
                unit_id = db.execute("INSERT INTO units (document_id, page, kind, content) VALUES (?, ?, ?, ?)",
                                     (document_id, unit.page, unit.kind, unit.content)).lastrowid
                db.executemany("INSERT INTO vectors VALUES (?, ?)",
                               [(unit_id, _normalized(v).tobytes()) for v in unit_vectors])

    def fail(self, document_id: str, error: str) -> None:
        with self._transaction() as db:
            self._fail(db, "id = ?", (document_id,), error)

    def list(self, owner: str) -> list[DocumentInfo]:
        with self._transaction(write=False) as db:
            rows = db.execute(f"SELECT {_INFO} FROM documents WHERE owner = ? ORDER BY created, rowid", (owner,)).fetchall()
        return [_info(row) for row in rows]

    def get(self, owner: str, document_id: str) -> DocumentInfo | None:
        with self._transaction(write=False) as db:
            row = db.execute(f"SELECT {_INFO} FROM documents WHERE owner = ? AND id = ?", (owner, document_id)).fetchone()
        return _info(row) if row else None

    def delete(self, owner: str, document_id: str) -> bool:
        with self._transaction() as db:
            return db.execute("DELETE FROM documents WHERE owner = ? AND id = ?", (owner, document_id)).rowcount > 0

    def reserve(self, visual_pages: int, per_day: int) -> bool:
        """Compte des pages à lire si le quota sur 24 h le permet. Conservé après redémarrage ou suppression."""
        now = time.time()
        with self._transaction() as db:
            db.execute("DELETE FROM usage WHERE at <= ?", (now - DAY,))
            [used] = db.execute("SELECT COALESCE(SUM(visual_pages), 0) FROM usage").fetchone()
            if used + visual_pages > per_day:
                return False
            db.execute("INSERT INTO usage VALUES (?, ?)", (now, visual_pages))
        return True

    def search(self, owner: str, vector: Sequence[float], k: int) -> list[Document]:
        """Les `k` unités les plus proches (similarité cosinus). Une unité compte pour son meilleur vecteur."""
        with self._transaction(write=False) as db:
            rows = db.execute(
                "SELECT v.unit_id, v.vector FROM vectors v JOIN units u ON u.id = v.unit_id "
                "JOIN documents d ON d.id = u.document_id WHERE d.owner = ? AND d.status = 'ready' ORDER BY v.rowid",
                (owner,)).fetchall()
            if not rows:
                return []
            scores = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1) @ _normalized(vector)
            best: dict[int, None] = {}   # ordonné, sans doublon
            for i in np.argsort(-scores, kind="stable"):
                best.setdefault(rows[i][0])
                if len(best) == k:
                    break
            docs = []
            for unit_id in best:
                name, document_id, date, page, kind, content = db.execute(
                    "SELECT d.name, d.id, d.date, u.page, u.kind, u.content FROM units u "
                    "JOIN documents d ON d.id = u.document_id WHERE u.id = ?", (unit_id,)).fetchone()
                docs.append(Document(page_content=content, metadata={
                    "source": name, "document_id": document_id, "creationdate": date, "page": page, "kind": kind}))
        return docs
