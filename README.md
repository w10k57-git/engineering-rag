# Engineering RAG

RAG API backed by Qdrant vector search and a local embedding model. Accepts CSV documents, stores them as vectors, and answers questions using retrieved context passed to an LLM.

## Start

```bash
docker compose up -d
source setup_env.sh
```

## Ingest documents

```bash
curl -X POST "$API_URL/ingest" \
     -F "file=@data/engineering_rules.csv"
```

## Search (raw vector results, no LLM)

```bash
curl -X POST "$API_URL/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "Jak wypadły testy prototypu przyczepy lekkiej?", "limit": 3}'
```

## Ask (RAG — retrieval + LLM)

```bash
curl -X POST "$API_URL/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "Jak wypadły testy prototypu przyczepy lekkiej?"}'
```

```bash
curl -X POST "$API_URL/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "Kiedy planowane są pierwsze testy przyczepy ciężkiej PC-01?"}'
```

```bash
curl -X POST "$API_URL/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "Jakie problemy wykryto podczas testów zimowych?"}'
```

```bash
curl -X POST "$API_URL/ask" \
     -H "Content-Type: application/json" \
     -d '{"query": "Jaki był wskaźnik reklamacji dla serii PL-02 i co go spowodowało?"}'
```

## Ask direct (LLM only, no retrieval)

```bash
curl -X POST "$API_URL/ask-direct" \
     -H "Content-Type: application/json" \
     -d '{"query": "Jak wypadły testy prototypu przyczepy lekkiej?"}'
```

## Clear collection

```bash
curl -X DELETE "$API_URL/collection"
```

---

> **Embedding model** runs inside the API container (no separate service). The model is downloaded from HuggingFace on first startup and cached in a Docker volume.
