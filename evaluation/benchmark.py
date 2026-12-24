"""Benchmark the application's own parts. Calls no language model, costs nothing.

    python -m evaluation.benchmark        about 3 minutes, on the CPU

- Retrieval: is the passage with the answer among the results? 500 SQuAD questions
- Semantic cache: does similarity separate duplicates? 2,000 Quora, 1,000 PAWS pairs
- Overhead: what does the pipeline itself cost, with instant fake models?

Writes docs/benchmark.json and two figures.
"""

import json
import logging
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import _local  # noqa: F401

_storage = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ["QDRANT_URL"] = str(Path(_storage.name) / "qdrant")
os.environ["POSTGRES_URL"] = f"sqlite:///{Path(_storage.name, 'b.sqlite').as_posix()}"
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
os.environ["ANSWER_MODE"] = "documents"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score

from app.config import settings
from app.infra.keywords import terms
from app.infra.providers import Generation, provider
from app.infra.startup import prepare_storage
from app.infra.vector_store import vector_store
from app.knowledge.chunking import chunk_text
from app.pipeline.quality import same_intent
from app.pipeline.retriever import retrieve
from evaluation import public_datasets
from evaluation.plots import BLUE, GREEN, GREY, ORANGE, percent, save, style
from evaluation.public_datasets import STUDY, contains

BOOTSTRAPS = 2000
DEPTH = 10
APPLICATION = "Application (hybrid, score floor)"


def embed(texts: list[str]) -> np.ndarray:
    matrix = np.array(provider.embed(texts), dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def interval(values: np.ndarray, statistic=np.mean) -> list[float]:
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(values), (BOOTSTRAPS, len(values)))
    return [float(v) for v in np.percentile(statistic(values[picks], axis=1), [2.5, 97.5])]


# --- Retrieval ---------------------------------------------------------------
def exact_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25(chunks: list[str], queries: list[str], words=terms, k1=1.2, b=0.75) -> np.ndarray:
    """Classic keyword ranking, as a baseline without any neural network."""
    counts = [Counter(words(c)) for c in chunks]
    lengths = np.array([sum(c.values()) for c in counts])
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    postings: dict[str, list[tuple[int, int]]] = {}
    for index, count in enumerate(counts):
        for word, frequency in count.items():
            postings.setdefault(word, []).append((index, frequency))
    scores = np.zeros((len(queries), len(chunks)))
    for row, query in enumerate(queries):
        for word in set(words(query)):
            found = postings.get(word, [])
            idf = math.log(1 + (len(chunks) - len(found) + 0.5) / (len(found) + 0.5))
            for index, tf in found:
                scores[row, index] += idf * tf * (k1 + 1) / (tf + norm[index])
    return scores


def fuse(*rankings: np.ndarray) -> np.ndarray:
    """Reciprocal rank fusion: combine rankings whose scores are not comparable."""
    total = np.zeros(rankings[0].shape)
    for scores in rankings:
        ranks = (-scores).argsort(axis=1).argsort(axis=1)
        total += 1 / (60 + ranks + 1)
    return total


def first_hits(scores, chunks, questions) -> np.ndarray:
    """Rank of the first passage with the answer, infinity if not in the top 10."""
    ranks = np.full(len(questions), np.inf)
    for row, question in enumerate(questions):
        for rank, index in enumerate(np.argsort(-scores[row])[:DEPTH], 1):
            article, text = chunks[index]
            if article == question["article"] and contains(text, question["golds"]):
                ranks[row] = rank
                break
    return ranks


def application(chunks, matrix, questions) -> tuple[np.ndarray, dict]:
    """The same questions through the application's own index and retriever."""
    prepare_storage()
    by_article: dict[str, list] = {}
    for (article, text), vector in zip(chunks, matrix, strict=True):
        points = by_article.setdefault(article, [])
        payload = {"chunk_id": f"{article}#{len(points)}", "text": text}
        points.append((vector.tolist(), payload))
    for article, points in by_article.items():
        vector_store.replace_document("benchmark", article, points)
    ranks, passages, characters, times = np.full(len(questions), np.inf), [], [], []
    provider.embed_query("warm up")
    for row, question in enumerate(questions):
        start = time.perf_counter()
        documents = retrieve(question["question"], "benchmark")
        times.append((time.perf_counter() - start) * 1000)
        passages.append(len(documents))
        characters.append(sum(len(d["text"]) for d in documents))
        for rank, doc in enumerate(documents, 1):
            if doc["document"] == question["article"] and contains(
                doc["text"], question["golds"]
            ):
                ranks[row] = rank
                break
    settings.hybrid_search = False
    embeddings_only = []
    provider._embeddings.clear()
    for question in questions:
        start = time.perf_counter()
        retrieve(question["question"], "benchmark")
        embeddings_only.append((time.perf_counter() - start) * 1000)
    settings.hybrid_search = True
    return ranks, {
        "mean_passages": float(np.mean(passages)),
        "mean_characters": float(np.mean(characters)),
        "p50_ms": float(np.median(times)),
        "p50_ms_embeddings_only": float(np.median(embeddings_only)),
    }


def retrieval() -> dict:
    documents, questions = public_datasets.squad()
    answerable = np.array([not q["unanswerable"] for q in questions])
    asked = [q for q in questions if not q["unanswerable"]]
    texts = [q["question"] for q in questions]
    with_instruction = embed([settings.query_instruction + t for t in texts])
    plain = embed(texts)

    ranks, result = {}, {}
    for size, overlap in ((200, 30), (400, 60), (800, 120)):
        chunks = [(n, c) for n, t in documents.items() for c in chunk_text(t, size, overlap)]
        start = time.perf_counter()
        matrix = embed([c for _, c in chunks])
        seconds = time.perf_counter() - start
        print(f"chunks of {size}: {len(chunks)} in {seconds:.0f} s", flush=True)
        dense = with_instruction @ matrix.T
        if size != 400:
            ranks[f"Embeddings, chunks of {size}"] = first_hits(
                dense[answerable], chunks, asked
            )
            continue
        keyword = bm25([c for _, c in chunks], texts)
        for name, scores in (
            ("Keywords (BM25)", keyword),
            ("Keywords, exact words", bm25([c for _, c in chunks], texts, exact_words)),
            ("Embeddings, no instruction", plain @ matrix.T),
            ("Embeddings", dense),
            ("Hybrid", fuse(dense, keyword)),
        ):
            ranks[name] = first_hits(scores[answerable], chunks, asked)
        ranks[APPLICATION], result["application"] = application(chunks, matrix, asked)
        best = dense.max(axis=1)
        result["score_floor"] = [
            {
                "floor": floor,
                "answerable_declined": float((best[answerable] < floor).mean()),
                "unanswerable_declined": float((best[~answerable] < floor).mean()),
            }
            for floor in (0.50, 0.55, 0.60, 0.65, 0.70)
        ]
        result["chunks"] = len(chunks)
        result["chunks_per_second"] = len(chunks) / seconds

    saved = STUDY / "questions.json"
    if saved.exists():  # the study's embedding model, from its stored results
        by_id = {q["id"]: q for q in json.loads(saved.read_text(encoding="utf-8"))}
        found = np.full(len(asked), np.inf)
        for row, question in enumerate(asked):
            for rank, doc in enumerate(by_id[question["id"]]["documents"], 1):
                if doc["document"] == question["article"] and contains(
                    doc["text"], question["golds"]
                ):
                    found[row] = rank
                    break
        ranks["qwen3-embedding:0.6b (study)"] = found

    result["questions"] = len(asked)
    result["methods"] = {}
    for name, found in ranks.items():
        row = {}
        for k in (1, 3, 5, 10):
            if k == 10 and ("study" in name or name == APPLICATION):
                continue  # these return only five passages
            row[f"hit@{k}"] = float((found <= k).mean())
        row["hit@5_ci"] = interval((found <= 5).astype(float))
        row["mrr@5"] = float(np.where(found <= 5, 1 / found, 0).mean())
        result["methods"][name] = row
    for k in (1, 5):
        result[f"application_minus_embeddings_hit@{k}_ci"] = interval(
            (ranks[APPLICATION] <= k).astype(float) - (ranks["Embeddings"] <= k)
        )

    figure, axis = plt.subplots(figsize=(8, 5))
    for name, color in (
        ("Hybrid", GREEN),
        ("Embeddings", BLUE),
        ("Keywords (BM25)", ORANGE),
    ):
        depth = range(1, DEPTH + 1)
        axis.plot(depth, [(ranks[name] <= k).mean() for k in depth], color=color,
                  linewidth=2, marker="o", markersize=5, label=name)
    axis.axvline(settings.retrieval_top_k, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.set_xticks(range(1, DEPTH + 1))
    style(axis, f"Retrieval on {len(asked)} SQuAD questions (dashed line: the app's setting)",
          "Passages given to the model", "Questions whose answer is among them")
    percent(axis, "y")
    axis.legend(frameon=False, loc="lower right")
    save(figure, "retrieval.png")
    return result


# --- Semantic cache ----------------------------------------------------------
def cache() -> dict:
    result, curves = {}, {}
    for name, load in (("quora", public_datasets.quora), ("paws", public_datasets.paws)):
        pairs = load()
        half = len(pairs)
        matrix = embed([p["a"] for p in pairs] + [p["b"] for p in pairs])
        score = (matrix[:half] * matrix[half:]).sum(axis=1)
        same = np.array([p["equivalent"] for p in pairs])
        guard = np.array([same_intent(p["a"], p["b"]) for p in pairs])
        models = {settings.embedding_model: score}
        saved = STUDY / f"{name}.json"
        if saved.exists():
            rows = json.loads(saved.read_text(encoding="utf-8"))
            models["qwen3-embedding:0.6b"] = np.array([r["score"] for r in rows])
        result[name] = {"pairs": half, "equivalent": int(same.sum()), "models": {}}
        for model, values in models.items():
            table = []
            for threshold in np.arange(0.70, 0.991, 0.01):
                hit = guard & (values >= threshold - 1e-9)
                true, false = int((hit & same).sum()), int((hit & ~same).sum())
                table.append(
                    {
                        "threshold": round(float(threshold), 2),
                        "hit_rate": true / int(same.sum()),
                        "false_hits": false,
                        "precision": true / max(1, true + false),
                    }
                )
            rng = np.random.default_rng(0)
            samples = [rng.integers(0, half, half) for _ in range(500)]
            result[name]["models"][model] = {
                "average_precision": float(average_precision_score(same, values)),
                "average_precision_ci": [
                    float(v)
                    for v in np.percentile(
                        [average_precision_score(same[s], values[s]) for s in samples],
                        [2.5, 97.5],
                    )
                ],
                "with_guard": [r for r in table if r["threshold"] in (0.85, 0.9, 0.95)],
            }
            if name == "quora":
                curves[model] = table
        print(name, "done", flush=True)

    figure, axis = plt.subplots(figsize=(8, 5))
    for (model, table), color in zip(curves.items(), (BLUE, ORANGE), strict=False):
        axis.plot([r["hit_rate"] for r in table], [r["precision"] for r in table],
                  color=color, linewidth=2, label=model.split("/")[-1])
        mark = next(r for r in table if r["threshold"] == 0.9)
        axis.plot(mark["hit_rate"], mark["precision"], "o", color=color, markersize=8,
                  markeredgecolor="white", markeredgewidth=2)
    style(axis, "Cache matches before a model confirms them (dots: threshold 0.90)",
          "Duplicates recognised (Quora)", "Hits that are really duplicates")
    percent(axis, "x", "y")
    axis.legend(frameon=False, loc="lower left")
    save(figure, "cache_embeddings.png")
    return result


# --- Overhead ----------------------------------------------------------------
def overhead(requests: int = 300) -> dict:
    """Latency and throughput of everything except the language models."""
    from fastapi.testclient import TestClient

    from app.main import app

    def instant(tier, system, user, max_tokens=None):
        answer = "YES" if max_tokens else "Full-time employees receive 25 days."
        return Generation(answer, 400, 40, f"fake-{tier}", tier)

    provider.generate = instant
    result = {}

    def measure(client, name, queries, workers):
        def ask(query):
            start = time.perf_counter()
            response = client.post("/v1/query", json=query)
            assert response.status_code == 200, response.text
            return (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            times = list(pool.map(ask, queries))
        result[name] = {
            "workers": workers,
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "requests_per_second": len(times) / (time.perf_counter() - start),
        }

    with TestClient(app) as client:
        logging.disable(logging.INFO)
        client.post("/v1/admin/ingest")
        repeated = {"query": "How many vacation days do full-time employees receive?"}
        client.post("/v1/query", json=repeated)

        def fresh(label):
            # Different words, so that neither the cache nor the embedding cache helps.
            return [
                {"query": f"How many vacation days does employee {label} {i} receive?",
                 "use_cache": False}
                for i in range(requests)
            ]

        measure(client, "cache hit", [repeated] * requests, 1)
        measure(client, "cache miss", fresh("a"), 1)
        measure(client, "cache hit, 8 clients", [repeated] * requests, 8)
        measure(client, "cache miss, 8 clients", fresh("b"), 8)
    return result


def main() -> None:
    results = {
        "embedding_model": settings.embedding_model,
        "overhead": overhead(),  # first, with only the sample documents indexed
        "retrieval": retrieval(),
        "cache": cache(),
    }
    path = Path("docs/benchmark.json")
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
