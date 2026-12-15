from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_chain.config import IndexingSettings
from rag_chain.indexing import embeddings as embeddings_module
from rag_chain.indexing.embeddings import gemini_embeddings


def test_fabrique_gemini_sans_appel_reseau(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fausse-cle-pour-test")
    emb = gemini_embeddings()
    assert isinstance(emb, GoogleGenerativeAIEmbeddings)
    assert emb.model.endswith("gemini-embedding-001")


def test_fabrique_utilise_le_modele_des_reglages(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fausse-cle-pour-test")
    emb = gemini_embeddings(IndexingSettings(embedding_model="text-embedding-004"))
    assert emb.model.endswith("text-embedding-004")


def test_plus_de_controle_de_quota_dans_l_indexing():
    # Le contrôle de quota sera fait par utilisateur, côté API/agent.
    assert not hasattr(embeddings_module, "QuotaSafeEmbeddings")
    assert not hasattr(embeddings_module, "is_rate_limit_error")
