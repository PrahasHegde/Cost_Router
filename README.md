# RAG Cost Router

Open-source infrastructure for cost-aware RAG inference.

## Features

- Semantic response caching
- Similarity-based cache lookup
- Small/large model routing
- Retrieval-aware routing
- Local open-weight models
- Cost estimation
- Latency tracking
- Prometheus metrics
- Grafana dashboard
- Docker deployment
- Automated evaluation

## Architecture

[diagram]

## Quick Start

docker compose up

## API

POST /query

## Dashboard

Grafana: localhost:3000

## Metrics

- Cache hit rate
- P50/P95 latency
- Model distribution
- Token usage
- Estimated cost
- Cost saved

## Models

...

## Evaluation

...

## License

Apache-2.0