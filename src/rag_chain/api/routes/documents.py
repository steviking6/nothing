"""Routes des PDF importés : `POST`, `GET` et `DELETE /documents`. Chaque client ne voit que les siens."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict

from rag_chain.api.security import authenticate, enforce_limit, owner_of
from rag_chain.library import DocumentInfo, Library, UploadError

router = APIRouter(prefix="/documents", tags=["documents"])

Client = Annotated[str | None, Depends(authenticate)]


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: str             # "processing", "ready" ou "failed"
    error: str | None       # raison de l'échec
    kind: str | None        # "slides" ou "document", connu une fois l'import terminé
    pages: int
    visual_pages: int       # pages lues comme des images
    warnings: list[str]     # points à vérifier, par exemple un chiffre douteux dans un tableau


def _library(request: Request) -> Library:
    return request.app.state.library


async def _read_body(request: Request, limit: int) -> bytes:
    """Corps de la requête, abandonné dès qu'il dépasse `limit`."""
    too_large = HTTPException(status_code=413, detail=f"Fichier trop lourd : {limit / 1e6:g} Mo au maximum.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise too_large
    return bytes(body)


@router.post(
    "",
    status_code=202,
    response_model=DocumentOut,
    openapi_extra={"requestBody": {
        "required": True, "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}}}},
)
async def upload(request: Request, client: Client, name: Annotated[str, Query(max_length=500)]) -> DocumentInfo:
    """Importe un PDF, envoyé tel quel dans le corps. L'import continue en arrière-plan : suivre `status`."""
    # Corps brut plutôt que formulaire : la clé et la limite sont vérifiées avant de lire le fichier.
    enforce_limit(request, client)
    library = _library(request)
    data = await _read_body(request, library.settings.max_file_bytes)
    try:
        return await run_in_threadpool(library.submit, owner_of(client), name, data)
    except UploadError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from None


@router.get("", response_model=list[DocumentOut])
def list_documents(request: Request, client: Client) -> list[DocumentInfo]:
    return _library(request).list(owner_of(client))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, request: Request, client: Client) -> DocumentInfo:
    if info := _library(request).get(owner_of(client), document_id):
        return info
    raise HTTPException(status_code=404, detail="Document introuvable")


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, request: Request, client: Client) -> None:
    if not _library(request).delete(owner_of(client), document_id):
        raise HTTPException(status_code=404, detail="Document introuvable")
