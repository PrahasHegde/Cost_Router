<img src="frontend/public/icon.svg" alt="" width="56" align="left">

# RAG Cost Router

[![CI](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

RAG Cost Router is a question-answering service that spends as little as possible on language
models. It answers from your documents first, then from the web or general knowledge, and labels
every answer with its origin. Repeated questions come from a semantic cache, simple ones go to a small
model, and a large model steps in when the small one is not good enough.

![An answer from the web with its sources, the path it took and its cost](docs/figures/ui.png)

**Contents:** [Highlights](#highlights) · [Quick start](#quick-start) ·
[How it works](#how-it-works) · [Evaluation](#evaluation) · [API](#api) ·
[Configuration](#configuration) · [Deployment](#deployment) · [Development](#development) ·
[Limitations](#limitations)

## Highlights

- **Measured, not assumed.** The routing, cache and search were evaluated on public datasets, with
  confidence intervals and an account of [what did not work](docs/evaluation.md).
- **Cache hits are double-checked.** Similar wording is not enough: a model confirms that both
  questions mean the same. In the study, this halved the wrong hits.
- **Transparent answers.** The interface shows the path, cost and source passages of each answer.
- **Current information.** Questions about news, prices or versions are searched on the web and
  answered with numbered links. Answers and search results are both cached, so a repeated or
  related question needs no new search.
- **Your documents.** PDF, Word, text and Markdown, searched by meaning and by keywords.
- **No guessing about your organisation.** If no document covers such a question, the assistant is
  instructed to say so. Other questions are answered from the web or general knowledge.
- **Built for several teams.** Separate documents and caches, API keys, rate limits and daily
  budgets per tenant.
- **Keeps working at rate limits.** A backup model takes over when one reaches its limit. If all
  are used up, the matching passages or web results are shown instead of an error.
- **Your choice of models.** [Groq](https://groq.com) by default, or Ollama or any API compatible
  with OpenAI's, set separately for the small and the large model.

| Layer | Technology |
|---|---|
| API | Python, FastAPI |
| Web UI | React, TypeScript, Vite |
| Search and cache | Qdrant, `bge-small-en-v1.5` embeddings, BM25 |
| Web search | Tavily, or public search engines without a key |
| Database | PostgreSQL, or SQLite for local use |
| Monitoring | Prometheus, Grafana, JSON logs |

## Quick start

You need Python 3.11 or later, Node.js 22 or later and a free
[Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/PrahasHegde/Cost_Router.git
cd Cost_Router
cp .env.example .env          # then set GROQ_API_KEY, and TAVILY_API_KEY if you have one
pip install -r requirements.txt

python scripts/ingest.py      # index the sample documents
python scripts/dev.py         # build the web UI once and start the service
```

Open http://localhost:8000. Data is kept in `var/`, so no database server is needed.

Web search works without a key through public search engines, which may refuse at any time. A
[Tavily key](https://tavily.com) makes it reliable: its free plan covers about 500 searches a month.

### Docker Compose

```bash
docker compose up --build
curl -X POST http://localhost:8000/v1/admin/ingest     # index the sample documents
```

This runs the service with PostgreSQL, a Qdrant server, Prometheus, and Grafana at
http://localhost:3000 (`admin` / `admin`).

### Local models instead of Groq

With `WEB_SEARCH=off`, nothing leaves your machine in this setup. It downloads about 5 GB of
models:

```bash
docker compose -f docker-compose.yml -f deploy/docker-compose.local-models.yml up --build
```

Add `-f deploy/docker-compose.gpu.yml` for an NVIDIA GPU. With about 4 GB of GPU memory, also
set `LARGE_GPU_LAYERS=22` and `OLLAMA_CONTEXT_TOKENS=2048`, or the two chat models evict each
other and every switch takes seconds.

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{Confirmed<br/>cache match?}
    C -- yes --> A[Answer]
    C -- no --> R[Retrieve passages]
    R -- none relevant,<br/>documents only --> N[Decline]
    R -- current facts<br/>needed --> W[Search the web or<br/>reuse stored results]
    W --> T
    R --> T{Comparison or<br/>calculation?}
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Good<br/>enough?}
    V -- yes --> A
    V -- no --> L
    L --> A
```

1. **Cache.** A similar earlier question must pass a check for differing numbers, negations and
   opposites. A model then confirms that both questions mean the same.
2. **Retrieval.** Embeddings and keywords are searched together. If the
   documents do not answer the question, the model uses its general knowledge, or declines in
   documents-only mode.
3. **Web search.** Questions about the latest state of something are searched at once. For others,
   the model itself can ask for a search. Results are stored for 6 hours, or 15 minutes for topics
   such as news, weather and prices, and answers never outlive the results behind them.
4. **Routing.** Comparisons and calculations go straight to the large model, everything else to
   the small one.
5. **Verification.** The large model takes over if an answer was cut off, found nothing or is not
   supported by its sources. For models that return token probabilities (Ollama), a trained
   classifier decides instead.

Follow-ups such as "and in Spain?" are first rewritten into complete questions. Changing a
document, the prompt or a model retires the cached answers it affects. The
[architecture document](docs/architecture.md) describes the request flow and the design rules.

## Evaluation

All figures are for answers from documents. Web answers have not been evaluated yet. Costs are relative to always using the large model.

**Routing** on 500 SQuAD 2.0 questions, with `qwen3:1.7b` and `qwen3:4b-instruct` running locally
and the large model assumed to cost four times as much per token:

| Strategy | Correct answers | Cost |
|---|---:|---:|
| Always small | 61.0% | 26% |
| Keyword rules only | 64.6% | 51% |
| **Learned verifier** | **68.0%** | **52%** |
| Always large | 76.2% | 100% |

Routing halves the cost and gives up 8 points of accuracy. One threshold sets this trade-off.

**Hosted models** on 65 questions about the sample policies, with `gpt-oss-20b` and
`gpt-oss-120b` on Groq, the default setup:

| Strategy | Correct answers | Cost |
|---|---:|---:|
| Always small | 95% | 49% |
| **Routing (default)** | **97%** | **73%** |
| Always large | 97% | 100% |

The strategies differ by a single question. This set is too easy to separate the models, so the
larger study says more about routing.

**Components**

| Part | Result | Measured on |
|---|---|---|
| Hybrid search | Right passage first for 76% of questions, 64% with embeddings alone | 320 SQuAD questions |
| Cache check by a 4B model | Wrong hits cut from 82 to 42, duplicates found fall from 44% to 37% | 2,000 Quora pairs |
| Overhead without the models | 6 ms for a repeated question, 28 ms for a new one | Laptop CPU |
| Repetitive load | 87% cheaper than the large model alone, median 16 ms, 95th percentile 7.9 s | 300 requests, 37 distinct questions, local models |

The [evaluation report](docs/evaluation.md) covers the method, confidence intervals and error
analysis. To repeat the measurements:

```bash
pip install -r requirements-dev.txt
python -m evaluation.benchmark                  # search, cache, overhead; no API key needed
python scripts/run_experiment.py --squad 50     # both models on SQuAD, continues after a daily limit
python scripts/run_experiment.py --documents my_docs --questions my_questions.json
python scripts/load_test.py                     # needs a running server
```

The files in [data/eval](data/eval) show the expected format. `make study` reproduces the local
study with Ollama in about an hour on a 4 GB GPU.

## API

Interactive documentation is at `/docs` on a running server.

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

To add a document:

```bash
curl -F "file=@policy.pdf" http://localhost:8000/v1/documents/upload
```

### Endpoints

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

## Configuration

Settings are environment variables, or entries in a `.env` file copied from
[.env.example](.env.example). The most useful ones:

| Variable | Default | Effect |
|---|---|---|
| `GROQ_API_KEY` | | Key for the default models |
| `SMALL_MODEL`, `LARGE_MODEL` | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | Model for each tier |
| `BACKUP_MODEL` | `qwen/qwen3.8-27b` | Takes over when a model is at its limit or down. Not used for Ollama tiers |
| `SMALL_PROVIDER`, `LARGE_PROVIDER` | `groq` | `groq`, `ollama` or `openai` (any compatible API) |
| `ANSWER_MODE` | `auto` | `documents` declines everything your documents do not answer |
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

[app/config.py](app/config.py) lists every setting.

## Deployment

1. Set `ENVIRONMENT=production`, `ADMIN_API_KEY`, `POSTGRES_PASSWORD` and `GRAFANA_PASSWORD`
   in `.env`. In production, the service refuses to start without an admin key of at least
   16 characters.
2. Check the token prices. The defaults are Groq's list prices from December 2026.
3. Put a reverse proxy with TLS in front of the API.
4. Create an API key for each tenant:

   ```bash
   curl -X POST http://localhost:8000/v1/admin/keys \
     -H "X-API-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
     -d '{"tenant_id": "acme", "name": "web app"}'
   ```

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q                      # calls no model
python -m ruff check .

cd frontend && npm ci && npm run dev     # web UI with hot reload; needs scripts/dev.py
```

```
app/
  api/          HTTP endpoints, authentication, rate limiting
  pipeline/     cache, retrieval, routing, generation, verification, web, follow-ups
  knowledge/    reading, chunking and indexing documents
  infra/        database, vector store, model providers, web search, metrics, logs
frontend/       web UI
evaluation/     benchmarks, local study, statistics, figures, verifier training
scripts/        local server, ingestion, model comparison, load test
deploy/         Prometheus, Grafana, overrides for local models and GPU
data/           sample documents and evaluation questions
docs/           architecture, evaluation report, figures
tests/
```

CI runs the linter, the tests on SQLite and PostgreSQL, the UI build and the Docker build.

## Limitations

**Answers**

- Web answers are based on excerpts, not whole pages, and are only as good as the results. Search
  engines also return outdated pages, so check the linked sources for important facts.
- General answers rely on the model's training. They have no source and may be outdated.
- Neither web nor general answers are part of the evaluation.
- A confident wrong answer from the small model can go unnoticed. Without token probabilities, the
  check only compares the wording with the sources.
- Follow-ups are recognised by simple English rules and cost one extra call to the small model.

**Documents**

- Scanned PDFs need text recognition (OCR) first, and `.doc` files must be saved as `.docx`.
  Images, headers, footers and text boxes in Word files are ignored.
- The embedded Qdrant used without Docker slows down beyond about a thousand passages.

**Models**

- With Groq, questions and the retrieved passages leave your network. Web searches send a query
  to a search service. For confidential documents, use local models and `WEB_SEARCH=off`.
- Groq's free tier allows 100 requests a day per model, so about 300 with the backup. A question
  can take several requests; cached answers mostly take none.
- The backup model is not part of the evaluation, and its tokens are counted at the price of the
  model it replaces.
- The bundled verifier was trained for `qwen3:1.7b`. For another small model with token
  probabilities, retrain it with `scripts/train_verifier.py`.

## License

[Apache License 2.0](LICENSE)
