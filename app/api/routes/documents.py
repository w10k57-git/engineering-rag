import csv
import io

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.core.config import config
from app.core.vectors import VectorStore
from app.deps import get_store
from app.schemas.document import Document

router = APIRouter()


@router.post("/ingest")
async def ingest_csv(file: UploadFile = File(...), store: VectorStore = Depends(get_store)):
    content = await file.read()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8")))

    documents = []
    for row in reader:
        doc_id = row.get("id")
        text = row.get("text")
        if doc_id and text:
            documents.append(Document(id=doc_id, text=text.strip()))

    if not documents:
        raise HTTPException(status_code=400, detail="No valid rows found in CSV (expected 'id' and 'text' columns)")

    store.add_items(collection_name=config.COLLECTION_NAME, items=documents, text_field="text")

    return {"status": "success", "inserted_count": len(documents)}


class SearchRequest(BaseModel):
    query: str
    limit: int = 5


@router.post("/search")
def search(request: SearchRequest, store: VectorStore = Depends(get_store)):
    results = store.search(config.COLLECTION_NAME, request.query, Document, limit=request.limit)
    return {"results": [{"document": r.item, "score": r.score} for r in results]}


@router.delete("/collection")
def clear_collection(store: VectorStore = Depends(get_store)):
    deleted = store.delete_collection(config.COLLECTION_NAME)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Collection '{config.COLLECTION_NAME}' does not exist.")
    return {"status": "success", "collection": config.COLLECTION_NAME}
