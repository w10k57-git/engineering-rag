from fastapi import APIRouter

from app.api.routes import ask, documents

api_router = APIRouter()
api_router.include_router(documents.router)
api_router.include_router(ask.router)
