import pytest
from langchain_core.embeddings import Embeddings

from rag_chain.indexing.embeddings import QuotaSafeEmbeddings, gemini_embeddings, is_rate_limit_error


class QuotaError(Exception):
    pass


class RecordingEmbeddings(Embeddings):
    """Faux client : enregistre les appels et peut échouer sur commande."""

    def __init__(self, failures: list[Exception] | None = None):
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.failures = list(failures or [])

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        if self.failures:
            raise self.failures.pop(0)
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        if self.failures:
            raise self.failures.pop(0)
        return [float(len(text)), 2.0]


RATE_LIMIT = QuotaError("Error embedding content (RESOURCE_EXHAUSTED): 429 Quota exceeded")


def safe(inner, **kwargs):
    kwargs.setdefault("wait_min", 0)
    kwargs.setdefault("wait_max", 0)
    return QuotaSafeEmbeddings(inner, **kwargs)


def test_detection_des_erreurs_de_quota():
    assert is_rate_limit_error(RATE_LIMIT)
    assert is_rate_limit_error(Exception("429 Too Many Requests"))
    assert not is_rate_limit_error(Exception("400 INVALID_ARGUMENT"))


def test_resultats_dans_l_ordre_et_textes_identiques_embeddes_une_seule_fois():
    inner = RecordingEmbeddings()
    out = safe(inner).embed_documents(["a", "bb", "a", "ccc"])
    assert out == [[1.0, 1.0], [2.0, 1.0], [1.0, 1.0], [3.0, 1.0]]
    assert inner.document_calls == [["a", "bb", "ccc"]]


def test_cache_entre_deux_appels():
    inner = RecordingEmbeddings()
    emb = safe(inner)
    emb.embed_documents(["a", "bb"])
    emb.embed_documents(["bb", "dddd"])
    assert inner.document_calls == [["a", "bb"], ["dddd"]]


def test_decoupe_en_lots():
    inner = RecordingEmbeddings()
    safe(inner, batch_size=2).embed_documents(["a", "b", "c", "d", "e"])
    assert inner.document_calls == [["a", "b"], ["c", "d"], ["e"]]


def test_relance_seulement_le_lot_refuse_pour_quota():
    inner = RecordingEmbeddings()
    emb = safe(inner, batch_size=2)
    emb.embed_documents(["a", "b"])           # 1er lot, en cache
    inner.failures = [RATE_LIMIT]
    out = emb.embed_documents(["a", "b", "c"])
    assert inner.document_calls == [["a", "b"], ["c"], ["c"]]  # "c" relancé, "a" et "b" pas redemandés
    assert out[2] == [1.0, 1.0]


def test_une_autre_erreur_n_est_pas_relancee():
    inner = RecordingEmbeddings(failures=[ValueError("400 INVALID_ARGUMENT")])
    with pytest.raises(ValueError):
        safe(inner).embed_documents(["a"])
    assert len(inner.document_calls) == 1


def test_abandon_apres_le_nombre_maximal_de_tentatives():
    inner = RecordingEmbeddings(failures=[RATE_LIMIT] * 10)
    with pytest.raises(QuotaError):
        safe(inner, max_attempts=3).embed_documents(["a"])
    assert len(inner.document_calls) == 3


def test_questions_relancees_et_mises_en_cache_a_part_des_documents():
    inner = RecordingEmbeddings(failures=[RATE_LIMIT])
    emb = safe(inner)
    assert emb.embed_query("abc") == [3.0, 2.0]
    emb.embed_query("abc")
    assert inner.query_calls == ["abc", "abc"]   # 1 échec + 1 succès, puis cache
    emb.embed_documents(["abc"])                 # même texte, mais tâche « document » : pas le cache des questions
    assert inner.document_calls == [["abc"]]


def test_fabrique_gemini_sans_appel_reseau(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fausse-cle-pour-test")
    emb = gemini_embeddings()
    assert isinstance(emb, QuotaSafeEmbeddings)
    assert emb.inner.model.endswith("gemini-embedding-001")


def test_une_question_ne_reutilise_pas_le_vecteur_document_du_meme_texte():
    # Ajouté après coup : le test précédent n'embeddait la question qu'AVANT le document,
    # et un sabotage (questions servies depuis le cache des documents) passait inaperçu.
    inner = RecordingEmbeddings()
    emb = safe(inner)
    emb.embed_documents(["abc"])
    assert emb.embed_query("abc") == [3.0, 2.0]
    assert inner.query_calls == ["abc"]
