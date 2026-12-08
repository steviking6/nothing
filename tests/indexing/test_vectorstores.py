import pytest
from langchain_core.documents import Document

from rag_chain.indexing.vectorstores import build_vectorstore


def chunk(text, page):
    return Document(page_content=text, metadata={"source": "/data/cours.pdf", "page": page})


def test_retrouve_le_chunk_le_plus_proche(fake_embeddings):
    chunks = [chunk("ROS publish subscribe topics", 0), chunk("Git branches merge commits", 1),
              chunk("Gazebo simulation physics engine", 2)]
    store = build_vectorstore(chunks, fake_embeddings)
    best = store.similarity_search("how do git branches work", k=1)[0]
    assert best.metadata == {"source": "/data/cours.pdf", "page": 1}


def test_tous_les_chunks_sont_indexes_et_embeddes(fake_embeddings):
    chunks = [chunk(f"texte numéro {i}", i) for i in range(5)]
    store = build_vectorstore(chunks, fake_embeddings)
    assert len(store.similarity_search("texte", k=10)) == 5
    assert sorted(t for call in fake_embeddings.document_calls for t in call) == sorted(c.page_content for c in chunks)


def test_index_vide_refuse(fake_embeddings):
    with pytest.raises(ValueError):
        build_vectorstore([], fake_embeddings)
