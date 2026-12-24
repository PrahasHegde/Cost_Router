# Architecture

```mermaid
flowchart TD
    Q[POST /v1/query] --> A[Authenticate, resolve tenant, rate limit]
    A --> U[Rewrite a follow-up<br/>so that it stands alone]
    U --> E[Embed question]
    E --> C{Similar question cached<br/>and same intent?}
    C -- yes --> J{Same words, or<br/>a model confirms?}
    J -- yes --> R[Record and respond]
    J -- no --> F
    C -- no --> F{Same question<br/>in progress?}
    F -- yes, wait for it --> R
    F -- no --> D[Retrieve the tenant's chunks<br/>by meaning and keywords]
    D -- nothing relevant,<br/>documents only --> R
    D --> T{Comparison or<br/>calculation?}
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Answer good enough?}
    V -- yes --> W[Cache if verified]
    V -- no --> L
    L --> W
    W --> R
```

| Component | Role |
|---|---|
| React (`frontend/`) | Web UI, built to static files that FastAPI serves |
| FastAPI | API, authentication, rate limiting |
| Qdrant | Document chunks (embeddings and keyword vectors) and the semantic cache |
| PostgreSQL | Request log, tenants, budgets, rate limits, API keys |
| Groq | Both model tiers; each can use Ollama or another OpenAI-compatible API instead |
| fastembed | Embeddings, computed on the CPU inside the API process |
| Prometheus, Grafana | Metrics and dashboards |

Design rules:

- **Tenant filters run inside the vector search**, never on its results.
- **Two searches, one ranking.** Embeddings find meaning, BM25 finds exact words. Their ranks are
  fused, because their scores cannot be compared. The score floor and the router still use the
  cosine similarity.
- **Cached answers are versioned** by document revision, prompt and models. A change
  makes older entries unreachable, including those from requests still in flight.
- **Only verified answers are cached.** Answers that are ungrounded or say
  "not found" are not.
- **Every answer states its basis.** One prompt lets the model answer from the passages, answer
  from general knowledge, or say that the documents lack the answer, and mark which it did.
  Without a mark, the overlap with the passages decides. General answers show no sources.
- **Conversations end at the door.** A follow-up is rewritten into a complete question first, so
  search, routing and the cache never deal with a history.
- **At most two answers per question.** The small model may escalate, the large model's
  answer is final.
- **Identical simultaneous questions are answered once.** The others wait and share it.
- **Document updates are locked and restartable.** The content hash is written last, so a
  retry after a failure repeats the whole update, including cache invalidation.
- **Two ways to judge a small answer.** With token probabilities, the trained verifier
  decides. Groq returns none, so there an answer escalates if it was cut off, found nothing
  or is not supported by the retrieved text.
- **Rate limits of the provider are handled, not hidden.** Short ones are waited out. For
  longer ones the other model answers, and if both are used up the client is told when to
  retry.
- **Limits hold across processes.** Rate limits are counted in the database, so replicas share
  them and a restart does not reset them.
- **Storage may come later than the API.** If it is unavailable at start-up, the tables are
  created with the first request that reaches it.
- **An answer is never lost to bookkeeping.** Failures while caching or logging are
  recorded and the response is still sent.

Code layers, each importing only from those below it:

| Package | Contents |
|---|---|
| `app/api` | Endpoints and authentication |
| `app/pipeline`, `app/knowledge` | Answering questions, indexing documents |
| `app/infra` | PostgreSQL, Qdrant, model providers, metrics |
| `evaluation` | Uses the app; the app never imports it |
| `frontend` | Talks to the app only through the public API |
