<div align="center">

<img src="frontend/public/icon.svg" alt="" width="64">

# RAG Cost Router

**Answers from your documents and the web, using the large model only when it is needed.**

[![CI](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml/badge.svg)](https://github.com/PrahasHegde/Cost_Router/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) ·
[Reference](docs/reference.md) · [Architecture](docs/architecture.md) ·
[Evaluation](docs/evaluation.md)

</div>

![An answer from the web with its sources, the path it took and its cost](docs/figures/ui.png)

Many applications send every question to a large language model, even simple ones and those that
were answered a minute ago. RAG Cost Router sits in between. It reuses earlier answers, gives simple
questions to a small model, checks the result, and calls the large model only when necessary. Every
answer shows where it came from and what it cost.

| | Measured result |
|---|---|
| **Cost** | 52% of always using the large model, with 68% instead of 76% correct answers |
| **Search** | Right passage first for 76% of questions, 64% with embeddings alone |
| **Cache** | Wrong hits nearly halved by letting a model confirm each match |
| **Speed** | 6 ms for a repeated question, measured without the language models |

Conditions and trade-offs are under [Results](#results).

## Features

**Answers**

- Uses your documents first (PDF, Word, text, Markdown), then the web or general knowledge
- Cites passages and web pages, and labels the origin of every answer
- Understands follow-up questions such as "and in Spain?"
- Documents-only mode, which declines whatever your documents do not cover

**Cost control**

- Semantic cache for answers, and a second one for web results
- Two model tiers with automatic escalation, and daily budgets per tenant
- Dashboard for cost, savings, latency and feedback

**Operations**

- Separate documents, caches, API keys and rate limits for each tenant
- Backup model at rate limits; if every model is at its limit, matching passages are shown instead
- Prometheus metrics, a Grafana dashboard, structured logs and health checks
- Models from [Groq](https://groq.com), Ollama or any API compatible with OpenAI's

**Built with** Python, FastAPI, React, TypeScript, Qdrant, PostgreSQL or SQLite, and Docker.

## Quick start

You need Python 3.11+, Node.js 22+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/PrahasHegde/Cost_Router.git
cd Cost_Router
cp .env.example .env               # then set GROQ_API_KEY
pip install -r requirements.txt

python scripts/ingest.py           # index the sample documents
python scripts/dev.py              # build the web UI once and start the service
```

Open http://localhost:8000. No database server is needed; data is kept in `var/`.

For reliable web search, also set `TAVILY_API_KEY`. The free plan of [Tavily](https://tavily.com)
covers about 500 searches a month. Without a key, public search engines are used, which may refuse
at any time.

<details>
<summary><b>Run with Docker Compose</b></summary>

```bash
docker compose up --build
curl -X POST http://localhost:8000/v1/admin/ingest     # index the sample documents
```

This adds PostgreSQL, a Qdrant server, Prometheus, and Grafana at http://localhost:3000
(`admin` / `admin`).

</details>

<details>
<summary><b>Run with local models</b></summary>

With `WEB_SEARCH=off`, nothing leaves your machine. About 5 GB of models are downloaded.

```bash
docker compose -f docker-compose.yml -f deploy/docker-compose.local-models.yml up --build
```

Add `-f deploy/docker-compose.gpu.yml` for an NVIDIA GPU. With about 4 GB of GPU memory, also
set `LARGE_GPU_LAYERS=22` and `OLLAMA_CONTEXT_TOKENS=2048`, or the two chat models evict each
other and every switch takes seconds.

</details>

## How it works

```mermaid
flowchart LR
    Q[Question] --> C{Confirmed<br/>cache match?}
    C -- yes --> A[Answer]
    C -- no --> R[Search documents]
    R -- current facts<br/>needed --> W[Search the web or<br/>reuse stored results]
    R --> T{Comparison or<br/>calculation?}
    W --> T
    T -- no --> S[Small model]
    T -- yes --> L[Large model]
    S --> V{Good<br/>enough?}
    V -- yes --> A
    V -- no --> L
    L --> A
```

1. **Cache.** A similar earlier question must match in numbers, negations and opposites. A model
   then confirms that both questions mean the same.
2. **Documents.** Embeddings and keywords are searched together, and the two rankings are combined.
3. **Web.** Questions about current facts are searched at once; for others, the model can ask for
   a search. Results are reused for 6 hours, or 15 minutes for news, weather and prices.
4. **Routing.** Comparisons and calculations go to the large model, everything else to the small one.
5. **Verification.** The large model takes over if an answer was cut off, found nothing or is not
   supported by its sources. For models that return token probabilities, a trained classifier
   decides instead.

Changing a document, a model or the prompt version retires the cached answers it affects. The
[architecture document](docs/architecture.md) explains the design decisions.

## Results

**Routing** was studied on 500 SQuAD 2.0 questions with two local models, `qwen3:1.7b` and
`qwen3:4b-instruct`. Costs assume that the large model is four times as expensive per token.

| Strategy | Correct answers | Relative cost |
|---|---:|---:|
| Always small | 61.0% | 26% |
| Keyword rules only | 64.6% | 51% |
| **Learned verifier** | **68.0%** | **52%** |
| Always large | 76.2% | 100% |

<img src="docs/figures/cost_quality.png" alt="Share of correct answers against cost for each routing strategy" width="640">

Routing is a trade-off, not a free gain. It halves the cost and gives up 8 points of accuracy, and
one setting moves the balance.

**The default setup on Groq**, `gpt-oss-20b` and `gpt-oss-120b`, was compared on 65 questions about
the sample policies. It uses simpler checks than the learned verifier, because Groq returns no
token probabilities.

| Strategy | Correct answers | Relative cost |
|---|---:|---:|
| Always small | 95% | 49% |
| **Routing (default)** | **97%** | **73%** |
| Always large | 97% | 100% |

The strategies differ by a single question, so this set is too easy to rank them.

**Components**

| Part | Result | Measured on |
|---|---|---|
| Hybrid search | Right passage first for 76% of questions, 64% with embeddings alone | 320 SQuAD questions |
| Cache check by a 4B model | Wrong hits down from 82 to 42; duplicates found down from 44% to 37% | 2,000 Quora pairs |
| Overhead without the models | 6 ms for a repeated question, 28 ms for a new one | Laptop CPU |
| Repetitive load | 87% cheaper than the large model alone; median 16 ms, 95th percentile 7.9 s | 300 requests, 37 distinct questions, local models |

These results cover answers from documents. Web answers, general knowledge and the backup model have
not been evaluated. The [evaluation report](docs/evaluation.md) has the method, confidence
intervals, error analysis and what did not work.

<details>
<summary><b>Repeat the measurements</b></summary>

```bash
pip install -r requirements-dev.txt
python -m evaluation.benchmark                  # search, cache, overhead; no API key needed
python scripts/run_experiment.py --squad 50     # both models on SQuAD, continues after a daily limit
python scripts/run_experiment.py --documents my_docs --questions my_questions.json
python scripts/load_test.py                     # needs a running server
```

The files in [data/eval](data/eval) show the expected format. `make study` repeats the local study
with Ollama in about an hour on a 4 GB GPU.

</details>

## API

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many vacation days do full-time employees receive?"}'
```

The response contains the answer, its sources, the model used, the cost and the savings. The
[reference](docs/reference.md) lists all endpoints and settings, and a running server has
interactive documentation at `/docs`.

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

| Folder | Contents |
|---|---|
| [app/api](app/api) | Endpoints, authentication, rate limiting |
| [app/pipeline](app/pipeline) | Cache, retrieval, web, routing, generation, verification |
| [app/knowledge](app/knowledge) | Reading, chunking and indexing documents |
| [app/infra](app/infra) | Database, vector store, model providers, web search, metrics |
| [frontend](frontend) | Web UI |
| [evaluation](evaluation) | Benchmarks, local study, verifier training |
| [scripts](scripts) | Local server, ingestion, experiments, load test |
| [deploy](deploy) | Prometheus, Grafana, Compose files for local models and GPU |

CI runs the linter, the tests on SQLite and PostgreSQL, the UI build and the Docker build.

## Limitations

- **Accuracy.** A confident wrong answer from the small model can go unnoticed. General answers have
  no source and may be outdated.
- **Web.** Answers use excerpts instead of whole pages, and search results can be outdated. Check the
  linked sources for important facts.
- **Privacy.** With Groq, questions and passages leave your network, and web searches send a query to
  a search service. For confidential documents, use local models and `WEB_SEARCH=off`.
- **Quota.** Groq's free plan allows 100 requests a day per model, about 300 with the backup. A new
  question can take several requests, a repeated one usually none.
- **Files.** Scanned PDFs need text recognition first, and `.doc` files must be saved as `.docx`.
- **Scale.** The embedded Qdrant used without Docker slows down beyond about a thousand passages.
- **Language.** Some rules, such as those for follow-up questions and keyword search, are made for
  English.
- **Verifier.** The bundled classifier was trained for `qwen3:1.7b`. Retrain it for another small model
  with `scripts/train_verifier.py`.

## License

[Apache License 2.0](LICENSE)
