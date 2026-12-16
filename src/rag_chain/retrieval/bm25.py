"""Recherche lexicale BM25 : retrouve les chunks qui contiennent les mots exacts de la question.

Complète la recherche dense sur les termes rares (noms d'outils, sigles, identifiants)
que les embeddings rapprochent mal. Limite sur notre corpus : questions en français, cours en
anglais. BM25 ne rapproche alors que les mots communs aux deux langues (ROS, UML, middleware…).
"""

import re
import unicodedata

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents, découpé sur tout ce qui n'est pas une lettre ou un chiffre."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", text)


class BM25Search:
    def __init__(self, chunks: list[Document]):
        if not chunks:
            raise ValueError("Aucun chunk à indexer")
        self.chunks = list(chunks)
        self._bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks])
        self._vocabulary = [set(tokenize(c.page_content)) for c in self.chunks]

    def search(self, query: str, k: int) -> list[Document]:
        """Les k meilleurs chunks qui partagent au moins un mot avec la question.

        Les chunks sans mot commun sont exclus : leur rang ne voudrait rien dire dans la fusion.
        """
        terms = tokenize(query)
        if not terms:
            return []
        scores = self._bm25.get_scores(terms)
        matching = [i for i, vocab in enumerate(self._vocabulary) if vocab.intersection(terms)]
        # Tri stable : à score égal, l'ordre des chunks (fichier, page) départage.
        ranked = sorted(matching, key=lambda i: -scores[i])
        return [self.chunks[i] for i in ranked[:k]]
