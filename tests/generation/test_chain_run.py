"""`RAGChain.run` : la réponse et les chunks retrouvés, pour évaluer le retrieval et la génération ensemble."""

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from rag_chain.generation import Answer, Citation, RAGChain, RAGResult


class FixedRetriever(BaseRetriever):
    docs: list
    queries: list = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        return self.docs


DOCS = [
    Document(page_content="ROS 2 uses DDS for discovery.", metadata={"source": "/x/lecture03.pdf", "page": 45}),
    Document(page_content="Zyre uses UDP beacons.", metadata={"source": "/x/lecture04.pdf", "page": 37}),
]


def test_run_renvoie_la_reponse_et_les_chunks(structured_llm):
    llm = structured_llm({"answer": "Avec DDS.", "citations": [1], "answerable": True})
    result = RAGChain(retriever=FixedRetriever(docs=DOCS, queries=[]), llm=llm).run("Comment ?")
    assert isinstance(result, RAGResult)
    assert result.answer == Answer(text="Avec DDS.", citations=(Citation("lecture03.pdf", 46),), answerable=True)
    assert result.docs == DOCS


def test_run_interroge_le_retriever_une_seule_fois(structured_llm):
    retriever = FixedRetriever(docs=DOCS, queries=[])
    llm = structured_llm({"answer": "Avec DDS.", "citations": [1], "answerable": True})
    RAGChain(retriever=retriever, llm=llm).run("Comment ?")
    assert retriever.queries == ["Comment ?"] and len(llm.calls) == 1


def test_run_sans_chunk(structured_llm):
    llm = structured_llm({"answer": "x", "citations": [1], "answerable": True})
    result = RAGChain(retriever=FixedRetriever(docs=[], queries=[]), llm=llm).run("Question ?")
    assert result.answer.answerable is False and result.docs == [] and llm.calls == []


def test_invoke_et_run_donnent_la_meme_reponse(structured_llm):
    llm = structured_llm({"answer": "Avec DDS.", "citations": [1, 2], "answerable": True})
    chain = RAGChain(retriever=FixedRetriever(docs=DOCS, queries=[]), llm=llm)
    assert chain.invoke("Comment ?") == chain.run("Comment ?").answer
