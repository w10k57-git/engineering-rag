import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Generic, Sequence, Type, TypeVar

from fastembed import SparseTextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    CollectionDescription,
    CollectionInfo,
    Distance,
    Fusion,
    FusionQuery,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from .config import config
from .embedder import Embedder, get_embedder

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)

_DENSE = "dense"
_SPARSE = "sparse"
_BM25_MODEL = "Qdrant/bm25"


@dataclass
class ScoredResult(Generic[T]):
    item: T
    score: float


class VectorStore:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.embedder: Embedder = get_embedder(provider, model)
        self._sparse_model = SparseTextEmbedding(model_name=_BM25_MODEL)
        self.vec_client = self._get_qdrant_client()

    def _get_qdrant_client(self) -> QdrantClient:
        if config.QDRANT_URL:
            try:
                return QdrantClient(
                    url=config.QDRANT_URL,
                    api_key=config.QDRANT_API_KEY or None,
                    timeout=30,
                )
            except Exception as e:
                logger.error("Failed to connect to Qdrant at %s: %s", config.QDRANT_URL, e)
                raise ConnectionError(f"Could not connect to Qdrant at {config.QDRANT_URL}") from e
        else:
            logger.info("No QDRANT_URL set, using in-memory vector store")
            return QdrantClient(":memory:")

    def _embed_sparse(self, text: str) -> SparseVector:
        result = next(iter(self._sparse_model.embed([text])))
        return SparseVector(indices=result.indices.tolist(), values=result.values.tolist())

    def _ensure_collection(self, name: str) -> None:
        collections = self.get_collections()
        exists = any(c.name == name for c in collections)

        if exists:
            collection_info = self.vec_client.get_collection(collection_name=name)
            vectors_cfg = collection_info.config.params.vectors
            if isinstance(vectors_cfg, dict):
                actual_size = vectors_cfg.get(_DENSE, next(iter(vectors_cfg.values()))).size
            else:
                actual_size = -1

            if actual_size != self.embedder.vector_size:
                logger.info(
                    "Recreating collection %s (size: %s→%s, model: %s)",
                    name,
                    actual_size,
                    self.embedder.vector_size,
                    self.embedder.model,
                )
                self.vec_client.delete_collection(collection_name=name)
                exists = False

        if not exists:
            self.vec_client.create_collection(
                collection_name=name,
                vectors_config={
                    _DENSE: VectorParams(size=self.embedder.vector_size, distance=Distance.COSINE),
                },
                sparse_vectors_config={
                    _SPARSE: SparseVectorParams(index=SparseIndexParams(on_disk=False)),
                },
            )

    def get_collections(self) -> list[CollectionDescription]:
        return self.vec_client.get_collections().collections

    def get_collection(self, collection_name: str) -> CollectionInfo:
        return self.vec_client.get_collection(collection_name=collection_name)

    def create_embedding(self, text: str) -> list[float]:
        return self.embedder.embed([text])[0].tolist()

    def add_items(
        self,
        collection_name: str,
        items: Sequence[BaseModel],
        text_field: str = "text",
    ) -> None:
        self._ensure_collection(collection_name)
        points = []

        for item in items:
            item_dict = item.model_dump()

            if text_field not in item_dict:
                raise ValueError(f"Item missing required field: {text_field}")

            text = item_dict[text_field]
            dense_vec = self.create_embedding(text)
            sparse_vec = self._embed_sparse(text)
            raw_id = item_dict.get("id", str(uuid.uuid4()))
            try:
                item_id = int(raw_id)
            except (ValueError, TypeError):
                item_id = str(raw_id)

            points.append(
                PointStruct(
                    id=item_id,
                    vector={_DENSE: dense_vec, _SPARSE: sparse_vec},
                    payload=item_dict,
                )
            )

        self.vec_client.upsert(collection_name=collection_name, points=points, wait=True)

    def search(
        self,
        collection_name: str,
        query: str,
        result_type: Type[T],
        limit: int = 5,
        **kwargs,
    ) -> list[ScoredResult[T]]:
        self._ensure_collection(collection_name)
        dense_vec = self.create_embedding(query)
        sparse_vec = self._embed_sparse(query)

        results = self.vec_client.query_points(
            collection_name=collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using=_DENSE, limit=limit),
                Prefetch(query=sparse_vec, using=_SPARSE, limit=limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
            **kwargs,
        )

        return [
            ScoredResult(item=result_type(**pt.payload), score=pt.score)
            for pt in results.points
            if pt.payload is not None
        ]

    def delete_collection(self, collection_name: str) -> bool:
        if any(c.name == collection_name for c in self.get_collections()):
            self.vec_client.delete_collection(collection_name=collection_name)
            return True
        return False


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore()
