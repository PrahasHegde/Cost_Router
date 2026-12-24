# RAG Cost Router

[![CI](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

A question-answering service that keeps language model costs down. It answers from your
documents first and from general knowledge otherwise, and always says which of the two it was. It
answers repeated questions from a semantic cache, sends most others to a small model, and
escalates to a large model when the small one is not good enough. The models run on
[Groq](https://groq.com) by default; local models work too.

![Web UI](docs/figures/ui.png)

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Features](#features) ·
[Getting started](#getting-started) · [API](#api) · [Configuration](#configuration) ·
[Deployment](#deployment) · [Development](#development) · [Limitations](#limitations)

## Results

### Hosted models (default)

65 questions about the sample company policies, with `gpt-oss-20b` as the small and
`gpt-oss-120b` as the large model on Groq:

| Strategy | Correct answers | Cost |
|---|---:|---:|
| Always small | 95% | 49% |
| **Routing (default)** | **97%** | **73%** |
| Always large | 97% | 100% |

The median answer takes 0.35 s. The strategies differ by a single question: this set is too
easy to separate the models, so the larger study below says more about routing.

### Local models

500 questions from SQuAD 2.0, with `qwen3:1.7b` and `qwen3:4b-instruct` on a laptop with a
4 GB GPU:

| Strategy | Correct answers | Cost |
|---|---:|---:|
| Always small | 61.0% | 26% |
| Keyword rules only | 64.6% | 51% |
| **Learned verifier** | **68.0%** | **52%** |
| Always large | 76.2% | 100% |

Here the large model is assumed to cost four times as much per token. Routing halves the cost
and gives up 8 points of accuracy. One threshold sets this trade-off.

- **Cache:** having the 4B model confirm each match cuts wrong cache hits from 82 to 42 on
  2,000 Quora question pairs. The share of duplicates found drops from 44% to 37%.
- **Retrieval:** combining embeddings with keyword search puts the right passage first for 76%
  of 320 SQuAD questions, against 64% with embeddings alone.
- **Overhead:** without the language model, a repeated question takes 6 ms and a new one 28 ms.
- **Load:** 300 requests over 37 distinct questions cost 87% less than using only the large
  model. Median latency was 16 ms and the 95th percentile 7.9 s.

The [evaluation report](docs/evaluation.md) covers the method, confidence intervals, error
analysis and the approaches that did not work.

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{Confirmed<br/>cache match?}
    C -- yes --> A[Answer]
    C -- no --> R[Retrieve passages]
    R -- none relevant,<br/>documents only --> N[Decline]
    R --> T{Comparison or<br/>calculation?}
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Good<br/>enough?}
    V -- yes --> A
    V -- no --> L
    L --> A
```

1. **Cache.** A similar earlier question must pass a rule-based check for differing numbers,
   negations and opposites. A model then confirms that both questions mean the same.
2. **Retrieval.** Embeddings and keywords (BM25) are searched together. If no passage is relevant
   enough, the model uses its general knowledge. In documents-only mode the service declines
   without calling a model.
3. **Routing.** Comparisons and calculations go straight to the large model, everything else
   to the small one.
4. **Verification.** An answer that was cut off, found nothing or is not supported by the
   sources goes to the large model. For models that return token probabilities (Ollama), a
   trained classifier makes this decision instead.

The [architecture document](docs/architecture.md) has the full request flow and design rules.

## Features

- **General knowledge:** questions beyond the documents are answered too, labelled as such.
  A question about your organisation that no document answers is declined, not guessed
- **Follow-up questions:** "and in Spain?" is understood from the conversation
- **Multi-tenancy:** isolated documents and caches, API keys, rate limits and daily budgets
- **Hybrid search:** embeddings for meaning, keywords for names, codes and figures
- **Cache invalidation:** changing a document, prompt or model retires the affected answers
- **Concurrency safety:** document updates are locked, and identical simultaneous questions
  are answered once
- **Web UI:** chats with history and search, formatted answers, the path, cost and sources of
  every answer, document management and analytics, in light and dark, on desktop and mobile
- **Choice of models:** Groq, Ollama or any OpenAI-compatible API, set separately for each tier
- **Provider limits:** short rate limits are waited out, longer ones move to the other model
- **Observability:** Prometheus metrics, a Grafana dashboard and JSON logs

Built with FastAPI, React, TypeScript, Qdrant and PostgreSQL.

## Getting started

You need a free [Groq API key](https://console.groq.com/keys). Copy `.env.example` to `.env`
and set `GROQ_API_KEY`.

### Local

Requires Python 3.11 or later and Node.js 22 or later. Data is stored in `var/`, using SQLite
and an embedded Qdrant.

```bash
git clone https://github.com/PrahasHegde/Cost_Router.git
cd Cost_Router
cp .env.example .env          # then add your key
pip install -r requirements.txt

python scripts/ingest.py      # index the sample documents
python scripts/dev.py         # build the web UI once and start the service
```

Open http://localhost:8000 for the web UI or http://localhost:8000/docs for the API reference.

### Docker Compose

```bash
docker compose up --build
curl -X POST http://localhost:8000/v1/admin/ingest     # index the sample documents
```

This also starts PostgreSQL, a Qdrant server, Prometheus, and Grafana at
http://localhost:3000 (`admin` / `admin`).

### Local models instead of Groq

Nothing leaves your machine in this setup, but it downloads about 5 GB of models:

```bash
docker compose -f docker-compose.yml -f deploy/docker-compose.local-models.yml up --build
```

Add `-f deploy/docker-compose.gpu.yml` for an NVIDIA GPU. With about 4 GB of GPU memory, also
set `LARGE_GPU_LAYERS=22` and `OLLAMA_CONTEXT_TOKENS=2048`, or the two chat models evict each
other and every switch takes seconds.

## API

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

`basis` is `documents`, `general` or `none` (not found). Optional fields of a request:

| Field | Effect |
|---|---|
| `mode` | `auto` (default) or `documents`, which never uses general knowledge |
| `history` | Earlier messages as `{"role": "user" or "assistant", "content": "..."}`, for follow-ups |
| `use_cache` | `false` always writes a new answer |

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/query` | Ask a question |
| `POST` | `/v1/feedback` | Rate an answer; a wrong one is removed from the cache |
| `GET` | `/v1/stats` | Usage, cost and latency |
| `GET`, `POST` | `/v1/documents` | List or add documents |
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
| `SMALL_PROVIDER`, `LARGE_PROVIDER` | `groq` | `groq`, `ollama` or `openai` (any compatible API) |
| `ANSWER_MODE` | `auto` | `documents` declines everything your documents do not answer |
| `ESCALATION_THRESHOLD` | `0.25` | Lower values improve answers and raise cost. Needs token probabilities |
| `HYBRID_SEARCH` | `true` | Search by keywords as well as embeddings. Index the documents again after a change |
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Minimum similarity for a cache match |
| `CACHE_JUDGE` | `small` | Model that confirms matches: `off`, `small` or `large` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Requests per tenant; `0` disables the limit |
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
python -m pytest -q           # tests, without calling any model
python -m ruff check .        # lint

cd frontend && npm ci && npm run dev     # web UI with hot reload; needs scripts/dev.py
```

```
app/
  api/          HTTP endpoints, authentication, rate limiting
  pipeline/     cache, retrieval, routing, generation, verification
  knowledge/    document chunking and indexing
  infra/        database, vector store, model providers, metrics, logs
frontend/       web UI (React, TypeScript, Vite)
evaluation/     benchmarks, local study, statistics, figures, verifier training
scripts/        local server, ingestion, model comparison, load test
deploy/         Prometheus, Grafana, overrides for local models and GPU
data/           sample documents and evaluation questions
docs/           architecture, evaluation report, figures
tests/
```

To evaluate the service:

```bash
python -m evaluation.benchmark                        # retrieval, cache, overhead; no API key
python scripts/run_experiment.py --squad 50           # both models on SQuAD, resumable
python scripts/run_experiment.py --documents my_docs --questions my_questions.json
python scripts/load_test.py                           # needs a running server
```

The files in [data/eval](data/eval) show the expected formats. `make study` reproduces the
local study in about an hour on a 4 GB GPU, using Ollama.

## Limitations

- Only `.txt` and `.md` documents are supported.
- With Groq, questions and the retrieved passages are sent to Groq. Use local models for
  documents that must not leave your network.
- Groq's free tier allows 10 requests a minute and 100 a day per model.
- General answers come from the model's training. They cannot be checked against a source and may
  be outdated. There is no web search. The evaluation covers answers from documents only.
- Follow-ups are recognised by simple English rules and cost one extra small model call.
- A confident wrong answer from the small model is not noticed. Without token probabilities,
  the check only compares the wording with the sources.
- The bundled verifier was trained for `qwen3:1.7b`. Retrain it with
  `scripts/train_verifier.py` if you use another small model that returns token probabilities.
- The embedded Qdrant used without Docker slows down beyond about a thousand passages. Use a
  Qdrant server for more.

## License

Licensed under the [Apache License 2.0](LICENSE).
