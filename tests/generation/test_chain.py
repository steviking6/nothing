from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.generation import Answer, Citation, RAGChain


class FixedRetriever(BaseRetriever):
    docs: list
    queries: list = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        return self.docs


DOCS = [Document(page_content="ROS 2 uses DDS for discovery.", metadata={"source": "/x/lecture03.pdf", "page": 45})]


def test_retrieval_puis_generation(structured_llm):
    retriever = FixedRetriever(docs=DOCS, queries=[])
    llm = structured_llm({"answer": "Avec DDS.", "citations": [1], "answerable": True})
    result = RAGChain(retriever=retriever, llm=llm).invoke("Comment les nœuds se découvrent-ils ?")
    assert retriever.queries == ["Comment les nœuds se découvrent-ils ?"]
    assert result == Answer(text="Avec DDS.", citations=(Citation("lecture03.pdf", 46),), answerable=True)


def test_la_generation_recoit_la_question_d_origine(structured_llm):
    # Le retriever peut traduire pour chercher ; la réponse, elle, suit la langue de l'utilisateur.
    llm = structured_llm({"answer": "Avec DDS.", "citations": [1], "answerable": True})
    RAGChain(retriever=FixedRetriever(docs=DOCS, queries=[]), llm=llm).invoke("Comment les nœuds se découvrent-ils ?")
    assert "Comment les nœuds se découvrent-ils ?" in str(llm.calls[0][-1].content)


def test_aucun_chunk_retrouve(structured_llm):
    llm = structured_llm({"answer": "x", "citations": [1], "answerable": True})
    result = RAGChain(retriever=FixedRetriever(docs=[], queries=[]), llm=llm).invoke("Question ?")
    assert result.answerable is False and llm.calls == []
