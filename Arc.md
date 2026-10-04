                         ┌──────────────────────┐
                         │      FastAPI API     │
                         │       /v1/ask        │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   Request metrics    │
                         │ timer / request_id   │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   Query embedding    │
                         │  text → vector       │
                         └──────────┬───────────┘
                                    │
                                    ▼
                     ┌─────────────────────────────┐
                     │      Semantic Cache         │
                     │                             │
                     │ Qdrant                      │
                     │ cosine similarity           │
                     │ threshold + tenant filter   │
                     └──────────────┬──────────────┘
                                    │
                       ┌────────────┴────────────┐
                       │                         │
                    HIT│                         │ MISS
                       ▼                         ▼
              ┌────────────────┐       ┌──────────────────┐
              │ return cached  │       │ Query classifier │
              │ answer         │       │ complexity       │
              └───────┬────────┘       └────────┬─────────┘
                      │                         │
                      │              ┌──────────┴───────────┐
                      │              │                      │
                      │           SIMPLE                   HARD
                      │              │                      │
                      │              ▼                      ▼
                      │        Small model              Large model
                      │              │                       │
                      │              └───────────┬───────────┘
                      │                          │
                      │                          ▼
                      │                 ┌────────────────┐
                      │                 │      RAG       │
                      │                 │ retrieve docs  │
                      │                 └───────┬────────┘
                      │                         │
                      │                         ▼
                      │                 ┌────────────────┐
                      │                 │    Generator   │
                      │                 └───────┬────────┘
                      │                         │
                      └─────────────────────────┤
                                                ▼
                                  ┌────────────────────────┐
                                  │ Store semantic answer  │
                                  │ cost + latency + model │
                                  └───────────┬────────────┘
                                              │
                                              ▼
                                  ┌────────────────────────┐
                                  │ PostgreSQL / metrics   │
                                  └───────────┬────────────┘
                                              │
                                              ▼
                                  ┌────────────────────────┐
                                  │ Dashboard              │
                                  │ cost / latency / hits  │
                                  │ model distribution     │
                                  └────────────────────────┘