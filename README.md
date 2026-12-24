# RAG Cost Router

[![CI](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

A question-answering service for your documents that keeps language model costs down. It
answers repeated questions from a semantic cache, sends most others to a small model, and
escalates to a large model when the small one is probably wrong.

![Web UI](docs/figures/ui.png)

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Features](#features) ·
[Getting started](#getting-started) · [API](#api) · [Configuration](#configuration) ·
[Deployment](#deployment) · [Development](#development) · [Limitations](#limitations)

## Results

Routing on 500 questions from SQuAD 2.0, with `qwen3:1.7b` as the small model and
`qwen3:4b-instruct` as the large one:

| Strategy | Correct answers | Cost |
|---|---:|---:|
| Always small | 61.0% | 26% |
| Keyword rules only | 64.6% | 51% |
| **Learned verifier (default)** | **68.0%** | **52%** |
| Always large | 76.2% | 100% |

Cost is relative to always using the large model, assuming it is four times as expensive per
token. The default halves the cost and gives up 8 points of accuracy. One threshold sets
this trade-off.

- **Cache:** having a model confirm each match cuts wrong cache hits from 82 to 42 on 2,000
  Quora question pairs. The share of duplicates found drops from 44% to 37%.
- **Load:** 300 requests over 37 distinct questions cost 87% less than using only the large
  model. Median latency was 16 ms and the 95th percentile 7.9 s, on a laptop with a 4 GB GPU.

The [evaluation report](docs/evaluation.md) covers the method, confidence intervals, error
analysis and the approaches that did not work.

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{Confirmed<br/>cache match?}
    C -- yes --> A[Answer]
    C -- no --> R[Retrieve passages]
    R -- none relevant --> N[Decline]
    R --> T{Comparison or<br/>calculation?}
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Verifier:<br/>likely wrong?}
    V -- no --> A
    V -- yes --> L
    L --> A
```

1. **Cache.** A similar earlier question must pass a rule-based check for differing numbers,
   negations and opposites. The large model then confirms that both questions mean the same.
2. **Retrieval.** If no passage is relevant enough, the service declines without calling a
   chat model.
3. **Routing.** Comparisons and calculations go straight to the large model, everything else
   to the small one.
4. **Verification.** A classifier reads signals such as the small model's token
   probabilities and estimates whether the large model would do better.

The [architecture document](docs/architecture.md) has the full request flow and design rules.

## Features

- **Multi-tenancy:** isolated documents and caches, API keys, rate limits and daily budgets
- **Cache invalidation:** changing a document, prompt or model retires the affected answers
- **Concurrency safety:** document updates are locked, and identical simultaneous questions
  are answered once
- **Choice of models:** Ollama or any OpenAI-compatible API, set separately for each tier
- **Observability:** Prometheus metrics, a Grafana dashboard, JSON logs and a cost breakdown
  in the web UI

Built with FastAPI, Qdrant, PostgreSQL and Ollama.

## Getting started

### Local

Requires Python 3.11 or later and a running [Ollama](https://ollama.com). Data is stored in
`var/`, using SQLite and an embedded Qdrant.

```bash
git clone https://github.com/PrahasHegde/Cost_Router.git
cd Cost_Router
pip install -r requirements-dev.txt

ollama pull qwen3-embedding:0.6b
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct

python scripts/ingest.py      # index the sample documents
python scripts/dev.py         # start the service
```

Open http://localhost:8000 for the web UI or http://localhost:8000/docs for the API reference.

### Docker Compose

```bash
docker compose up --build
```

The first start downloads about 5 GB of models. When http://localhost:8000/ready returns `ok`,
index the sample documents:

```bash
curl -X POST http://localhost:8000/v1/admin/ingest
```

Grafana runs at http://localhost:3000 (`admin` / `admin`). To use an NVIDIA GPU, add the
override file:

```bash
docker compose -f docker-compose.yml -f deploy/docker-compose.gpu.yml up --build
```

## API

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many vacation days do full-time employees receive?"}'
```

Response, shortened:

```json
{
  "answer": "Full-time employees receive 25 days of paid vacation per calendar year according to the vacation policy.",
  "cache_hit": false,
  "route": "small",
  "model": "qwen3:1.7b",
  "router_reason": "low_complexity",
  "escalated": false,
  "groundedness": 1.0,
  "estimated_cost": 0.0000255,
  "cost_saved": 0.0000765,
  "sources": [
    {"document": "vacation_policy.txt", "chunk_id": "vacation_policy.txt#0", "score": 0.76}
  ]
}
```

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
| `GET` | `/health`, `/ready`, `/metrics` | Health checks and metrics |

## Configuration

Settings are environment variables, or entries in a `.env` file copied from
[.env.example](.env.example). The most useful ones:

| Variable | Default | Effect |
|---|---|---|
| `SMALL_MODEL`, `LARGE_MODEL` | `qwen3:1.7b`, `qwen3:4b-instruct` | Model for each tier |
| `SMALL_PROVIDER`, `LARGE_PROVIDER` | `ollama` | `ollama` or `openai` (any compatible API) |
| `ESCALATION_THRESHOLD` | `0.25` | Lower values improve answers and raise cost |
| `CACHE_SIMILARITY_THRESHOLD` | `0.90` | Minimum similarity for a cache match |
| `CACHE_JUDGE` | `large` | Model that confirms matches: `off`, `small` or `large` |
| `RATE_LIMIT_PER_MINUTE` | `60` | Requests per tenant; `0` disables the limit |
| `DEFAULT_DAILY_BUDGET` | `0` | USD per tenant and day; `0` means unlimited |

[app/config.py](app/config.py) lists every setting.

**GPUs with about 4 GB of memory:** set `LARGE_GPU_LAYERS=22` and
`OLLAMA_CONTEXT_TOKENS=2048`. Otherwise the two chat models evict each other from memory, and
each switch takes several seconds.

## Deployment

1. Set `ENVIRONMENT=production`, `ADMIN_API_KEY`, `POSTGRES_PASSWORD` and `GRAFANA_PASSWORD`
   in `.env`. In production, the service refuses to start without an admin key of at least
   16 characters.
2. Set the token prices to those of your models. The defaults are illustrative.
3. Put a reverse proxy with TLS in front of the API.
4. Create an API key for each tenant:

   ```bash
   curl -X POST http://localhost:8000/v1/admin/keys \
     -H "X-API-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
     -d '{"tenant_id": "acme", "name": "web app"}'
   ```

## Development

```bash
python -m pytest -q           # tests
python -m ruff check .        # lint
```

```
app/
  api/          HTTP endpoints, authentication, rate limiting
  pipeline/     cache, retrieval, routing, generation, verification
  knowledge/    document chunking and indexing
  infra/        database, vector store, model providers, metrics, logs
  static/       web UI
evaluation/     data collection, statistics, figures, verifier training
scripts/        local server, ingestion, benchmarks, load test
deploy/         Prometheus, Grafana, GPU override
data/           sample documents and evaluation questions
docs/           architecture, evaluation report, figures
tests/
```

To evaluate the service on your own data:

```bash
python scripts/run_experiment.py --documents my_docs --questions my_questions.json
python scripts/benchmark.py --pairs my_pairs.json     # cache threshold
python scripts/load_test.py                           # needs a running server
```

The files in [data/eval](data/eval) show the expected formats. `make study` reproduces the
published evaluation in about an hour on a 4 GB GPU.

## Limitations

- Only `.txt` and `.md` documents are supported.
- Small models often invent an answer when the documents contain none. The verifier catches
  only some of these cases.
- The bundled verifier was trained on Wikipedia questions for `qwen3:1.7b`. Retrain it with
  `scripts/train_verifier.py` if you change the small model.
- Rate limits are counted per process, not across replicas.

## License

Licensed under the [Apache License 2.0](LICENSE).
