from pydantic_ai import Agent

from app.core.config import config
from app.core.providers import get_model
from app.core.vectors import VectorStore
from app.schemas.document import Document

agent = Agent()


def _retrieve(query: str, store: VectorStore, limit: int = 3) -> list[str]:
    results = store.search(config.COLLECTION_NAME, query, Document, limit=limit)
    return [r.item.text for r in results]


def _resolve_model(provider: str | None, model: str | None):
    return get_model(
        provider=provider or config.DEFAULT_PROVIDER,
        model_name=model or config.DEFAULT_MODEL,
    )


async def ask(
    query: str,
    store: VectorStore,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, list[str]]:
    context_docs = _retrieve(query, store)
    context_text = "\n\n".join(context_docs)

    prompt = (
        "You are a helpful engineering assistant. "
        "Use the context below to answer the question. "
        "Synthesize the information into a concise answer in your own words — do not quote the context verbatim. "
        "If the context does not contain enough information, say so.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION:\n{query}"
    )

    result = await agent.run(prompt, model=_resolve_model(provider, model))
    return result.output, context_docs


async def ask_direct(
    query: str,
    provider: str | None = None,
    model: str | None = None,
) -> str:
    prompt = f"Answer the following question clearly and concisely:\n\nQUESTION:\n{query}"
    result = await agent.run(prompt, model=_resolve_model(provider, model))
    return result.output
