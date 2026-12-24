"""Experiments that measure whether caching and routing actually pay off."""

import time

from app.infra.providers import provider
from app.pipeline.cost import estimate_cost
from app.pipeline.generator import build_context, generate
from app.pipeline.quality import groundedness, same_intent
from app.pipeline.retriever import retrieve
from app.pipeline.router import router
from app.pipeline.service import NO_ANSWER, should_escalate
from evaluation.evaluator import is_correct, source_recall


def run_both_tiers(questions: list[dict], tenant_id: str, progress=print) -> list[dict]:
    """Answer every question with both models.

    Every routing strategy can then be scored from the same generations. The
    models run one after the other, not alternately: a GPU that only fits one
    would otherwise reload weights for every question.
    """
    contexts = [retrieve(q["question"], tenant_id) for q in questions]
    rows = []
    for question, documents in zip(questions, contexts, strict=True):
        features = router.features(question["question"], documents)
        rows.append(
            {
                "id": question["id"],
                "question": question["question"],
                "unanswerable": bool(question.get("unanswerable")),
                "source_recall": source_recall(
                    question, [d["document"] for d in documents]
                ),
                "top_score": features.retrieval_top_score,
                "heuristic_route": router.decide(features).route,
            }
        )
    for tier in ("small", "large"):
        warm = False
        for question, documents, row in zip(questions, contexts, rows, strict=True):
            if documents and not warm:
                generate("Hello", [], tier)  # keep load time out of the latency
                warm = True
            row[tier] = _run(question, documents, tier)
            verdict = "correct" if row[tier]["correct"] else "WRONG"
            progress(f"{tier:<6}{verdict:<8}{row['id']}", flush=True)
    return rows


def _run(question: dict, documents: list[dict], tier: str) -> dict:
    if not documents:
        return {
            "answer": NO_ANSWER,
            "correct": is_correct(question, NO_ANSWER),
            "escalate": False,
            "cost": 0.0,
            "latency_ms": 0.0,
        }
    text = question["question"]
    start = time.perf_counter()
    result = generate(text, documents, tier)
    latency_ms = (time.perf_counter() - start) * 1000
    grounded = groundedness(result.answer, build_context(documents), text)
    return {
        "answer": result.answer,
        # A truncated answer is broken even if the right words are in it.
        "correct": not result.truncated and is_correct(question, result.answer),
        "escalate": should_escalate(result, grounded, documents[0]["score"]),
        "cost": estimate_cost(tier, result.input_tokens, result.output_tokens),
        "latency_ms": latency_ms,
    }


def compare_strategies(rows: list[dict]) -> list[dict]:
    def attempts(row, strategy):
        if strategy == "always small":
            return ["small"]
        if strategy == "always large":
            return ["large"]
        if strategy == "oracle":
            return ["small" if row["small"]["correct"] else "large"]
        if row["heuristic_route"] == "large":
            return ["large"]
        if strategy == "router + escalation" and row["small"]["escalate"]:
            return ["small", "large"]
        return ["small"]

    strategies = [
        "always small", "always large", "router", "router + escalation", "oracle"
    ]
    report = []
    for strategy in strategies:
        used = [(row, attempts(row, strategy)) for row in rows]
        report.append(
            {
                "strategy": strategy,
                "accuracy": sum(row[t[-1]]["correct"] for row, t in used) / len(rows),
                "cost": sum(row[tier]["cost"] for row, t in used for tier in t),
                "mean_latency_ms": sum(
                    row[tier]["latency_ms"] for row, t in used for tier in t
                )
                / len(rows),
                "large_share": sum("large" in t for _, t in used) / len(rows),
            }
        )
    return report


def sweep_cache_threshold(pairs: list[dict]) -> dict:
    """How many paraphrases hit the cache, and how many different questions do."""
    texts = [p["a"] for p in pairs] + [p["b"] for p in pairs]
    vectors = provider.embed(texts)
    scored = []
    for index, pair in enumerate(pairs):
        a, b = vectors[index], vectors[index + len(pairs)]
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
        scored.append(
            {**pair, "score": dot / norm, "guard": same_intent(pair["a"], pair["b"])}
        )
    same = [s for s in scored if s["equivalent"]]
    different = [s for s in scored if not s["equivalent"]]
    table = []
    for step in range(70, 100, 2):
        threshold = step / 100
        table.append(
            {
                "threshold": threshold,
                "hit_rate": sum(s["score"] >= threshold and s["guard"] for s in same)
                / len(same),
                "false_hits": sum(
                    s["score"] >= threshold and s["guard"] for s in different
                ),
                "false_hits_without_guard": sum(
                    s["score"] >= threshold for s in different
                ),
            }
        )
    return {"pairs": scored, "table": table}
