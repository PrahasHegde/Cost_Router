# Architecture

```mermaid
flowchart TD
    Q[POST /v1/query] --> A[Authenticate, resolve tenant, rate limit]
    A --> E[Embed question]
    E --> C{Similar question cached<br/>and same intent?}
    C -- yes --> J{Same words, or<br/>large model confirms?}
    J -- yes --> R[Record and respond]
    J -- no --> F
    C -- no --> F{Same question<br/>in progress?}
    F -- yes, wait for it --> R
    F -- no --> D[Retrieve the tenant's chunks]
    D -- nothing relevant --> R
    D --> T{Comparison or<br/>calculation?}
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Verifier: would the<br/>large model fix it?}
    V -- unlikely --> W[Cache if verified]
    V -- likely --> L
    L --> W
    W --> R
```

| Component | Role |
|---|---|
| FastAPI | API, web UI, authentication, rate limiting |
| Qdrant | Document chunks and the semantic cache |
| PostgreSQL | Request log, tenants, budgets, API keys |
| Ollama / OpenAI-compatible API | Embeddings and both model tiers |
| Prometheus, Grafana | Metrics and dashboards |

Design rules:

- **Tenant filters run inside the vector search**, never on its results.
- **Cached answers are versioned** by document revision, prompt and models. A change
  makes older entries unreachable, including those from requests still in flight.
- **Only verified answers are cached.** Answers that are ungrounded or say
  "not found" are not.
- **At most two answers per question.** The small model may escalate, the large model's
  answer is final.
- **Identical simultaneous questions are answered once.** The others wait and share it.
- **Document updates are locked and restartable.** The content hash is written last, so a
  retry after a failure repeats the whole update, including cache invalidation.
- **An answer is never lost to bookkeeping.** Failures while caching or logging are
  recorded and the response is still sent.

Code layers, each importing only from those below it:

| Package | Contents |
|---|---|
| `app/api` | Endpoints and authentication |
| `app/pipeline`, `app/knowledge` | Answering questions, indexing documents |
| `app/infra` | PostgreSQL, Qdrant, model providers, metrics |
| `evaluation` | Uses the app; the app never imports it |
