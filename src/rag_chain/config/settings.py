"""Réglages de l'indexation, tels que retenus dans les notebooks 01 à 03."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IndexingSettings:
    # Chargement (notebook 01) : PyMuPDF, puis retrait des étapes d'animation.
    pdf_glob: str = "**/*.pdf"
    drop_overlay_steps: bool = True
    # Couvertures mesurées entre pages consécutives : < 0.92 (diapos différentes) ou >= 0.95 (étapes).
    overlay_coverage: float = 0.95

    # Chunking (notebook 03) : `recursive_1500_200`, soit une diapo par chunk sur nos cours.
    chunk_size: int = 1500
    chunk_overlap: int = 200

    # Embeddings (notebook 03).
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = 100  # maximum accepté par l'API Gemini par requête

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size doit être strictement positif")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap doit être compris entre 0 et chunk_size (exclu)")
        if not 0 < self.overlay_coverage <= 1:
            raise ValueError("overlay_coverage doit être dans ]0, 1]")
        if self.embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size doit être strictement positif")


DEFAULT_INDEXING_SETTINGS = IndexingSettings()
