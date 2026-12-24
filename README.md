# RAG Cost Router

Answers questions about your documents while spending as little as possible on language
models. Repeated questions come from a semantic cache, most others go to a small model, and
the large model steps in when the small one is probably wrong.

![Cost against quality](docs/figures/cost_quality.png)

## Results

Measured mainly on public datasets with real questions.
[Full study, including what did not work](docs/evaluation.md).

| Question | Answer |
|---|---|
| How good is the cache? | At the same similarity threshold, letting a model confirm each match cuts wrong hits from 82 to 42 on 2,000 Quora pairs, and from 126 to 29 on 300 adversarial PAWS pairs. It also loses some right ones (44% to 37% of duplicates found on Quora) |
| What does routing cost in quality? | On 500 SQuAD 2.0 questions: 52% of the cost for 68% correct, against 76% with the large model only |
| And on simple company policies? | 94% correct on 65 questions written for this project, the same as the large model, for 74% of the cost |
| How fast? | Median 16 ms in a load test with popular questions repeating, 0.7 s from the small model, on a laptop with a 4 GB GPU |
| Why not better? | Small models make up answers when the documents have none. With perfect routing, 81% would be possible at 40% of the cost |

## What it does

- **Semantic cache** with three checks: similarity, a rule-based intent guard, and a model
  that confirms both questions mean the same
- **Learned verifier** that reads the small model's token probabilities and escalates
  doubtful answers
- **Multi-tenant**: isolated documents and cache, API keys, rate limits, daily budgets
- **Correct under concurrency**: versioned cache entries, locked document updates, and
  identical simultaneous questions answered once
- **Local or hosted models** per tier: Ollama or any OpenAI-compatible API
- **Web UI**, Prometheus metrics, Grafana dashboard, JSON logs

[Architecture](docs/architecture.md)

![Web UI](docs/figures/ui.png)

## Quick start

### Without Docker

Needs Python 3.11+ and a running [Ollama](https://ollama.com).

```bash
pip install -r requirements-dev.txt
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:1.7b
ollama pull qwen3:4b-instruct
python scripts/ingest.py      # index the sample documents
python scripts/dev.py         # http://localhost:8000
```

This uses SQLite and an embedded Qdrant, both stored in `var/`.

### Docker

```bash
docker compose up --build
curl -X POST http://localhost:8000/v1/admin/ingest
```

The first start downloads about 5 GB of models. `http://localhost:8000/ready` returns `ok`
once they are in place. For an NVIDIA GPU:

```bash
docker compose -f docker-compose.yml -f deploy/docker-compose.gpu.yml up --build
```

| | |
|---|---|
| Web UI | http://localhost:8000 |
| API reference | http://localhost:8000/docs |
| Grafana | http://localhost:3000 (admin / admin) |

**GPU with about 4 GB?** Set `LARGE_GPU_LAYERS=22` and `OLLAMA_CONTEXT_TOKENS=2048`.
Otherwise the two chat models push each other out of memory, and every switch takes seconds.

## API

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many vacation days do full-time employees receive?"}'
```

The response contains the answer, its sources, the route taken and why, latency, cost and the
estimated saving.

| Endpoint | Purpose |
|---|---|
| `POST /v1/query` | Ask a question |
| `POST /v1/feedback` | Rate an answer; wrong ones leave the cache at once |
| `GET /v1/stats` | Usage, cost and latency |
| `GET, POST /v1/documents`, `DELETE /v1/documents/{name}` | Manage documents |
| `DELETE /v1/cache` | Empty the tenant's cache |
| `/v1/admin/keys`, `/v1/admin/tenants/{id}/budget`, `/v1/admin/ingest` | Administration |
| `/health`, `/ready`, `/metrics` | Operations |

## Project layout

```
app/
  api/          HTTP endpoints, authentication, rate limiting
  pipeline/     cache, retrieval, routing, generation, verification
  knowledge/    chunking and indexing of documents
  infra/        database, vector store, model providers, metrics, logs
  static/       web UI
evaluation/     data collection, statistics, figures, verifier training
scripts/        run locally, ingest, evaluate, load test
deploy/         Prometheus, Grafana, GPU override
data/           sample documents and evaluation questions
docs/           architecture, evaluation report, figures
tests/
```

`evaluation/` is not part of the production image, which needs no machine learning libraries.

## Evaluate it on your own documents

```bash
python scripts/run_experiment.py --documents my_docs --questions my_questions.json
python scripts/benchmark.py --pairs my_pairs.json     # cache threshold
python scripts/load_test.py                           # against a running server
```

`make study` repeats the full study. `scripts/train_verifier.py` trains the verifier from the
collected answers.

## Going to production

Copy `.env.example` to `.env` and set `ENVIRONMENT=production`, `ADMIN_API_KEY`,
`POSTGRES_PASSWORD` and `GRAFANA_PASSWORD`. The API will not start in production without an
admin key. Then issue one key per tenant:

```bash
curl -X POST http://localhost:8000/v1/admin/keys \
  -H "X-API-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "name": "web app"}'
```

Put a TLS reverse proxy in front of the API, and set the token prices to those of your models:
the defaults are illustrative.

## Limits

- Accepts `.txt` and `.md` files only.
- Rate limits are counted per process.
- The bundled verifier was trained on Wikipedia questions for `qwen3:1.7b`. Retrain it when you
  change the small model.

## License

[Apache-2.0](LICENSE)
