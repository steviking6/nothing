# API du RAG : index construit en mémoire au démarrage, à partir des PDF embarqués dans l'image.
#
#   docker build -t rag-chain .
#   docker run --rm -p 8000:8000 --env-file .env -v rag-library:/app/data/library rag-chain
#
# Le volume garde les PDF importés par les clients. Sans lui, ils disparaissent avec le conteneur.
#
# Les clés (GOOGLE_API_KEY, RAG_API_KEYS, LANGSMITH_*) sont passées à l'exécution, jamais copiées dans l'image.

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    RAG_PDF_DIR=/app/data/raw \
    RAG_LIBRARY_DIR=/app/data/library

WORKDIR /app

# Dépendances d'abord (couche mise en cache tant que pyproject.toml et uv.lock ne changent pas).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY src ./src
RUN uv sync --frozen

COPY data/raw ./data/raw

# Lecture seule suffit : pas de chown (il dupliquerait tout le .venv dans une nouvelle couche).
RUN useradd --create-home app && install -d -o app -g app /app/data/library
USER app
VOLUME /app/data/library

EXPOSE 8000

# La construction de l'index prend du temps au démarrage : marge avant le premier contrôle.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "rag_chain.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
