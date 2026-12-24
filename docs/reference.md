# API and configuration reference

Interactive API documentation is at `/docs` on a running server.

## Asking a question

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many vacation days do full-time employees receive?"}'
```

Response, shortened:

```json
{
  "answer": "Full-time employees receive 25 days of paid vacation per calendar year.",
  "cache_hit": false,
  "route": "small",
  "basis": "documents",
  "model": "openai/gpt-oss-20b",
  "router_reason": "low_complexity",
  "escalated": false,
  "latency_ms": 346,
  "estimated_cost": 0.000102,
  "sources": [
    {"document": "vacation_policy.txt", "chunk_id": "vacation_policy.txt#0", "score": 0.89, "text": "..."}
  ]
}
```

`basis` is `documents`, `web`, `general` or `none` (not found). Web answers add `searched_at`, and
`url` for each source. Optional fields of a request:

| Field | Effect |
|---|---|
| `mode` | `auto` (default), `documents` (nothing else is used) or `web` (always searches the web) |
| `history` | Earlier messages as `{"role": "user" or "assistant", "content": "..."}`, for follow-ups |
| `use_cache` | `false` always writes a new answer |

## Adding a document

```bash
curl -F "file=@policy.pdf" http://localhost:8000/v1/documents/upload
```

## Endpoints

With `ADMIN_API_KEY` set, requests need an `X-API-Key` header, except for `/v1/info`, health checks
and metrics. The `/v1/admin` endpoints need the admin key itself.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/query` | Ask a question |
| `POST` | `/v1/feedback` | Rate an answer; a wrong one is removed from the cache |
| `GET` | `/v1/stats` | Usage, cost and latency |
| `GET`, `POST` | `/v1/documents` | List or add documents |
| `POST` | `/v1/documents/upload` | Add a PDF, Word, text or Markdown file (form field `file`) |
| `DELETE` | `/v1/documents/{name}` | Delete a document |
| `DELETE` | `/v1/cache` | Clear the tenant's cache |
| `POST` | `/v1/admin/ingest` | Index the bundled documents |
| `GET`, `POST` | `/v1/admin/keys` | List or create API keys |
| `DELETE` | `/v1/admin/keys/{key_id}` | Revoke an API key |
| `PUT` | `/v1/admin/tenants/{tenant_id}/budget` | Set a daily budget |
| `GET` | `/v1/info` | Configured models, and whether a key is required |
| `GET` | `/health`, `/ready`, `/metrics` | Health checks and metrics |

## Settings

Settings are environment variables, or entries in a `.env` file copied from
[.env.example](../.env.example). The most useful ones are below; [app/config.py](../app/config.py)
lists them all.

| Variable | Default | Effect |
|---|---|---|
| `GROQ_API_KEY` | | Key for the default models |
| `SMALL_MODEL`, `LARGE_MODEL` | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | Model for each tier |
| `BACKUP_MODEL` | `qwen/qwen3.8-27b` | Takes over when a model is at its limit or down. Not used for Ollama tiers |
| `SMALL_PROVIDER`, `LARGE_PROVIDER` | `groq` | `groq`, `ollama` or `openai` (any compatible API) |
| `ANSWER_MODE` | `auto` | Default for `mode` above: `auto`, `documents` or `web` |
| `ESCALATION_THRESHOLD` | `0.25` | Lower values improve answers and raise cost. Needs token probabilities |
| `WEB_SEARCH` | `auto` | Tavily if its key is set, otherwise public search engines. `off` disables it |
| `TAVILY_API_KEY` | | Key for [Tavily](https://tavily.com) |
| `WEB_TTL_SECONDS`, `WEB_LIVE_TTL_SECONDS` | `21600`, `900` | How long web results are reused, in general and for news, prices and the like |
| `HYBRID_SEARCH` | `true` | Search by keywords as well as embeddings. Index the documents again after a change |
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Minimum similarity for a cache match |
| `CACHE_JUDGE` | `small` | Model that confirms matches: `off`, `small` or `large` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Requests per tenant; `0` disables the limit |
| `MAX_UPLOAD_MB` | `25` | Largest file that can be uploaded |
| `DEFAULT_DAILY_BUDGET` | `0` | USD per tenant and day; `0` means unlimited |
