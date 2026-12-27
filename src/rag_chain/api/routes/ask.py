"""Routes : `POST /ask` (question → réponse sourcée) et `GET /health`."""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from rag_chain.api.security import authenticate, enforce_limit, owner_of
from rag_chain.config import DEFAULT_GENERATION_SETTINGS

logger = logging.getLogger(__name__)

router = APIRouter()

Question = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=DEFAULT_GENERATION_SETTINGS.max_question_chars),
]


class AskRequest(BaseModel):
    question: Question
    corpus: Literal["demo", "mine"] = "demo"   # les cours fournis, ou les PDF importés par le client


class CitationOut(BaseModel):
    source: str   # nom du fichier PDF
    page: int     # numérotation humaine (à partir de 1)


class AskResponse(BaseModel):
    answer: str
    answerable: bool          # False : les documents ne contiennent pas la réponse
    citations: list[CitationOut]


@router.get("/health")
def health(request: Request) -> dict:
    if getattr(request.app.state, "chain", None) is None:
        raise HTTPException(status_code=503, detail="Index en cours de construction")
    return {"status": "ok"}


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request, client: Annotated[str | None, Depends(authenticate)]) -> AskResponse:
    library = getattr(request.app.state, "library", None)
    if body.corpus == "mine" and not (library and library.has_documents(owner_of(client))):
        raise HTTPException(status_code=409, detail="Aucun document prêt : importe un PDF avec POST /documents")
    enforce_limit(request, client)   # après validation : une question refusée (422) ne compte pas
    # Route synchrone : FastAPI l'exécute dans un thread, les appels Gemini ne bloquent pas la boucle.
    try:
        chain = library.chain(owner_of(client)) if body.corpus == "mine" else request.app.state.chain
        answer = chain.invoke(body.question)
    except Exception:
        # Le détail (quota, clé, réseau) reste dans les logs : il peut contenir des informations sensibles.
        logger.exception("Échec de la chaîne RAG")
        raise HTTPException(status_code=503, detail="Service temporairement indisponible") from None
    return AskResponse(
        answer=answer.text,
        answerable=answer.answerable,
        citations=[CitationOut(source=c.source, page=c.page) for c in answer.citations],
    )
