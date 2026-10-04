import time

from datetime import (
    datetime,
    timezone,
)

from uuid import uuid4


from fastapi import (
    FastAPI,
    HTTPException,
)


from fastapi.responses import Response


from prometheus_client import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)


from app.cache import (
    lookup as cache_lookup,
    store as cache_store,
)


from app.config import settings


from app.cost import estimate_cost


from app.db import (
    init_db,
    mark_cache_feedback,
    record_request,
)


from app.generator import generator


from app.ingest import ingest


from app.metrics import (
    CACHE_FEEDBACK,
    CACHE_HITS,
    CACHE_MISSES,
    CACHE_SIMILARITY,
    ESTIMATED_COST,
    MODEL_REQUESTS,
    REQUESTS,
    REQUEST_LATENCY,
    ROUTER_SCORE,
    TOKENS,
)


from app.ollama_client import ollama


from app.retriever import retrieve


from app.router import router


from app.schemas import (
    FeedbackRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)


from app.qdrant_store import (
    vector_store,
)


app = FastAPI(

    title="RAG Cost Router",

    version="2.0.0",
)


@app.on_event("startup")
def startup():

    init_db()

    vector_store.ensure_all()


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health():

    return HealthResponse(

        status="ok",

        services={

            "ollama": ollama.health(),

        },
    )


@app.get("/metrics")
def metrics():

    return Response(

        generate_latest(),

        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/admin/ingest")
def admin_ingest():

    count = ingest()

    return {
        "chunks_indexed": count
    }


@app.post("/feedback")
def feedback(
    request: FeedbackRequest,
):

    updated = mark_cache_feedback(

        request.request_id,

        request.cache_correct,
    )

    if not updated:

        raise HTTPException(

            status_code=404,

            detail="Cache request not found",
        )

    CACHE_FEEDBACK.labels(

        correct=str(
            request.cache_correct
        ).lower()

    ).inc()

    return {
        "updated": True
    }


@app.post(
    "/query",
    response_model=QueryResponse,
)
def query(
    request: QueryRequest,
):

    request_id = str(
        uuid4()
    )

    start = time.perf_counter()

    REQUESTS.inc()

    # -----------------------------------------------------
    # 1. Semantic cache
    # -----------------------------------------------------

    cached, query_vector = cache_lookup(

        request.query,

        request.tenant_id,
    )


    if cached:

        latency_ms = (

            time.perf_counter()
            -
            start

        ) * 1000


        CACHE_HITS.inc()

        CACHE_SIMILARITY.observe(
            cached["score"]
        )


        REQUEST_LATENCY.observe(
            latency_ms / 1000
        )


        record_request({

            "request_id": request_id,

            "created_at": (
                datetime.now(
                    timezone.utc
                )
            ),

            "tenant_id": request.tenant_id,

            "query": request.query,

            "cache_hit": True,

            "cache_similarity": (
                cached["score"]
            ),

            "route": "cache",

            "model": cached.get(
                "model"
            ),

            "router_reason": (
                "semantic_cache"
            ),

            "latency_ms": latency_ms,

            "input_tokens": 0,

            "output_tokens": 0,

            "estimated_cost": 0,

            "cache_correct": None,

            "knowledge_version": (
                settings.knowledge_version
            ),

            "prompt_version": (
                settings.prompt_version
            ),
        })


        return QueryResponse(

            request_id=request_id,

            answer=cached["answer"],

            cache_hit=True,

            cache_similarity=cached[
                "score"
            ],

            route="cache",

            model=cached.get(
                "model"
            ),

            router_reason=(
                "semantic_cache"
            ),

            latency_ms=latency_ms,

            estimated_cost=0,
        )


    # -----------------------------------------------------
    # 2. Cache miss
    # -----------------------------------------------------

    CACHE_MISSES.inc()


    # -----------------------------------------------------
    # 3. Retrieval
    # -----------------------------------------------------

    documents, _ = retrieve(
        request.query
    )


    # -----------------------------------------------------
    # 4. Router
    # -----------------------------------------------------

    features = router.features(

        request.query,

        documents,
    )


    decision = router.decide(
        features
    )


    ROUTER_SCORE.observe(
        decision.score
    )


    # -----------------------------------------------------
    # 5. Generation
    # -----------------------------------------------------

    result = generator.generate(

        query=request.query,

        documents=documents,

        route=decision.route,
    )


    model = result["model"]


    # -----------------------------------------------------
    # 6. Cost
    # -----------------------------------------------------

    estimated_cost = estimate_cost(

        model=model,

        input_tokens=result[
            "input_tokens"
        ],

        output_tokens=result[
            "output_tokens"
        ],
    )


    MODEL_REQUESTS.labels(
        model=model
    ).inc()


    TOKENS.labels(
        model=model,
        type="input",
    ).inc(
        result["input_tokens"]
    )


    TOKENS.labels(
        model=model,
        type="output",
    ).inc(
        result["output_tokens"]
    )


    ESTIMATED_COST.labels(
        model=model
    ).inc(
        estimated_cost
    )


    # -----------------------------------------------------
    # 7. Semantic cache write
    # -----------------------------------------------------

    cache_store(

        query=request.query,

        answer=result["answer"],

        model=model,

        tenant_id=request.tenant_id,

        vector=query_vector,
    )


    # -----------------------------------------------------
    # 8. Metrics + DB
    # -----------------------------------------------------

    latency_ms = (

        time.perf_counter()
        -
        start

    ) * 1000


    REQUEST_LATENCY.observe(
        latency_ms / 1000
    )


    record_request({

        "request_id": request_id,

        "created_at": (
            datetime.now(
                timezone.utc
            )
        ),

        "tenant_id": request.tenant_id,

        "query": request.query,

        "cache_hit": False,

        "cache_similarity": None,

        "route": decision.route,

        "model": model,

        "router_reason": decision.reason,

        "latency_ms": latency_ms,

        "input_tokens": (
            result["input_tokens"]
        ),

        "output_tokens": (
            result["output_tokens"]
        ),

        "estimated_cost": estimated_cost,

        "cache_correct": None,

        "knowledge_version": (
            settings.knowledge_version
        ),

        "prompt_version": (
            settings.prompt_version
        ),
    })


    sources = [

        {

            "document": d["document"],

            "chunk_id": d["chunk_id"],

            "score": d["score"],
        }

        for d in documents
    ]


    return QueryResponse(

        request_id=request_id,

        answer=result["answer"],

        cache_hit=False,

        route=decision.route,

        model=model,

        router_reason=decision.reason,

        latency_ms=latency_ms,

        estimated_cost=estimated_cost,

        input_tokens=(
            result["input_tokens"]
        ),

        output_tokens=(
            result["output_tokens"]
        ),

        sources=sources,
    )