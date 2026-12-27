"""Réglages de l'indexation, tels que retenus dans les notebooks 01 à 03."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IndexingSettings:
    # Chargement (notebook 01) : PyMuPDF, puis retrait des étapes d'animation.
    pdf_glob: str = "**/*.pdf"
    drop_overlay_steps: bool = True
    # Couvertures mesurées entre pages consécutives : < 0.92 (diapos différentes) ou >= 0.95 (étapes).
    overlay_coverage: float = 0.95
    # Pages périmées, jamais indexées : (nom du fichier, pages en numérotation humaine, à partir de 1).
    # Introduction.pdf p. 6 à 8 : horaires, notation, groupes et règles sur l'IA de 2023/24, contredits par
    # SER_Course_Organisation.pdf (WS26). À revoir si le PDF est remplacé : les numéros peuvent changer.
    excluded_pages: tuple[tuple[str, tuple[int, ...]], ...] = (("Introduction.pdf", (6, 7, 8)),)

    # Chunking (notebook 03) : `recursive_1500_200`, soit une diapo par chunk sur nos cours.
    chunk_size: int = 1500
    chunk_overlap: int = 200

    # Embeddings (notebook 03).
    embedding_model: str = "gemini-embedding-001"

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size doit être strictement positif")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap doit être compris entre 0 et chunk_size (exclu)")
        if not 0 < self.overlay_coverage <= 1:
            raise ValueError("overlay_coverage doit être dans ]0, 1]")
        if any(page < 1 for _, pages in self.excluded_pages for page in pages):
            raise ValueError("excluded_pages : les pages commencent à 1")


DEFAULT_INDEXING_SETTINGS = IndexingSettings()


RETRIEVAL_METHODS = ("dense", "hybrid")


@dataclass(frozen=True)
class RetrievalSettings:
    """Retrieval retenu dans le notebook 04 : `dense` (similarité cosinus, top-k).

    Il a battu MMR, l'hybride dense + BM25 et le multi-query sur 100 questions « étudiant ».
    L'hybride reste disponible (`method="hybrid"`) ; `candidates`, `rrf_constant` et les poids ne servent qu'à lui.

    La traduction de la question dans la langue des documents (`translate_question`) est désactivée par défaut :
    sur le jeu doré (LangSmith, 2026-12-16), elle ne change aucun classement du dense, l'embedding Gemini étant
    multilingue. Elle reste utile pour l'hybride (BM25 compare des mots exacts). Activée, la langue est détectée
    une fois, à la construction du retriever, sauf si `kb_language` la fixe.
    """

    method: str = "dense"     # "dense" ou "hybrid"
    k: int = 10               # chunks renvoyés (choix de Stevi ; le notebook 04 a évalué k = 5)

    # Traduction de la question dans la langue de la base de connaissance.
    translate_question: bool = False
    kb_language: str | None = None             # None = détectée sur les documents indexés
    llm_model: str = "gemini-3.5-flash-lite"   # détection de langue et traduction

    # Hybride seulement : dense + BM25 (mots exacts), fusionnés par RRF.
    candidates: int = 20      # chunks récupérés par chaque méthode avant la fusion
    rrf_constant: float = 60  # valeur de l'article RRF (Cormack et al., 2009)
    dense_weight: float = 1.0
    bm25_weight: float = 1.0  # 0 pour revenir au dense seul

    def __post_init__(self) -> None:
        if self.method not in RETRIEVAL_METHODS:
            raise ValueError(f"method doit être l'une de {RETRIEVAL_METHODS}, reçu : {self.method!r}")
        if self.k <= 0:
            raise ValueError("k doit être strictement positif")
        if self.kb_language is not None and not self.kb_language.strip():
            raise ValueError("kb_language doit être None (détection) ou un nom de langue")
        if self.candidates < self.k:
            raise ValueError("candidates doit être supérieur ou égal à k")
        if self.rrf_constant <= 0:
            raise ValueError("rrf_constant doit être strictement positif")
        if self.dense_weight < 0 or self.bm25_weight < 0:
            raise ValueError("les poids doivent être positifs ou nuls")
        if self.dense_weight == 0 and self.bm25_weight == 0:
            raise ValueError("au moins une méthode doit avoir un poids non nul")


DEFAULT_RETRIEVAL_SETTINGS = RetrievalSettings()


@dataclass(frozen=True)
class GenerationSettings:
    """Génération de la réponse à partir des chunks retrouvés (garde-fous dans `rag_chain.generation`)."""

    model: str = "gemini-3.8-flash"
    temperature: float = 0.0          # certains modèles Gemini ignorent ce réglage (avertissement de LangChain)
    max_context_chars: int = 20_000   # >= 10 chunks de 1500 caractères (k et chunk_size retenus)
    max_question_chars: int = 2_000
    no_answer: str = "Je ne sais pas : les documents fournis ne contiennent pas cette information."

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model ne doit pas être vide")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature doit être dans [0, 2]")
        if self.max_context_chars <= 0 or self.max_question_chars <= 0:
            raise ValueError("les limites de taille doivent être strictement positives")
        if not self.no_answer.strip():
            raise ValueError("no_answer ne doit pas être vide")


DEFAULT_GENERATION_SETTINGS = GenerationSettings()
