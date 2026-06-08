from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.vectors import VectorStore
from app.deps import get_store
from app.services import chat

router = APIRouter()


class AskRequest(BaseModel):
    query: str
    provider: str | None = None
    model: str | None = None


@router.post("/ask")
async def ask(request: AskRequest, store: VectorStore = Depends(get_store)):
    try:
        answer, context_docs = await chat.ask(request.query, store, request.provider, request.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"answer": answer, "context_used": context_docs}


@router.post("/ask-direct")
async def ask_direct(request: AskRequest):
    try:
        answer = await chat.ask_direct(request.query, request.provider, request.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"answer": answer}
