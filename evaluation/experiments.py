"""Experiments that measure whether caching and routing actually pay off."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import settings
from app.infra.providers import Generation, RateLimitedError
from app.pipeline.cost import estimate_cost
from app.pipeline.generator import SYSTEM_PROMPT, build_context, generate
from app.pipeline.quality import groundedness
from app.pipeline.retriever import retrieve
from app.pipeline.router import router
from app.pipeline.service import NO_ANSWER, should_escalate
from evaluation.evaluator import is_correct, source_recall

SAVED = Path("var/experiment_answers.jsonl")
MAX_WAIT = 120  # seconds; anything longer is a daily limit


def generate_saved(query: str, documents: list[dict], tier: str) -> tuple[Generation, float]:
    """Generate and return the latency too, reusing answers from earlier runs.

    Hosted models have daily limits, so an interrupted run must be able to
    continue the next day without paying for the same answers again.
    """
    model = settings.large_model if tier == "large" else settings.small_model
    recipe = [model, tier, SYSTEM_PROMPT, build_context(documents), query]
    key = hashlib.sha256(json.dumps(recipe).encode()).hexdigest()
    if SAVED.exists():
        for line in SAVED.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["key"] == key:
                return Generation(**row["result"]), row["latency_ms"]
    while True:
        start = time.perf_counter()
        try:
            result = generate(query, documents, tier)
            break
        except RateLimitedError as exc:
            if exc.retry_after > MAX_WAIT:
                raise
            time.sleep(exc.retry_after + 1)
    latency_ms = (time.perf_counter() - start) * 1000
    row = {"key": key, "latency_ms": latency_ms, "result": vars(result)}
    with SAVED.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row) + "\n")
    return result, latency_ms


def run_both_tiers(
    questions: list[dict], tenant_id: str, is_correct=is_correct, progress=print
) -> list[dict]:
    """Answer every question with both models.

    Every routing strategy can then be scored from the same generations. Local
    models run one after the other, not alternately: a GPU that only fits one
    would otherwise reload weights for every question.

    If a hosted model reaches its daily limit, only the questions that both have
    answered are returned. The next run continues from there.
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
    local = "ollama" in (settings.small_provider, settings.large_provider)

    def run_tier(tier: str) -> None:
        if local:
            generate("Hello", [], tier)  # keep load time out of the latency
        for question, documents, row in zip(questions, contexts, rows, strict=True):
            try:
                row[tier] = _run(question, documents, tier, is_correct)
            except RateLimitedError as exc:
                hours = exc.retry_after / 3600
                progress(f"{tier}: daily limit reached, next request in {hours:.1f} h")
                return
            verdict = "correct" if row[tier]["correct"] else "WRONG"
            progress(f"{tier:<6}{verdict:<8}{row['id']}", flush=True)

    with ThreadPoolExecutor(1 if local else 2) as pool:
        list(pool.map(run_tier, ("small", "large")))
    return [row for row in rows if "small" in row and "large" in row]


def _run(question: dict, documents: list[dict], tier: str, is_correct) -> dict:
    if not documents:
        return {
            "answer": NO_ANSWER,
            "correct": is_correct(question, NO_ANSWER),
            "escalate": False,
            "cost": 0.0,
            "latency_ms": 0.0,
        }
    text = question["question"]
    result, latency_ms = generate_saved(text, documents, tier)
    grounded = groundedness(result.answer, build_context(documents), text)
    return {
        "answer": result.answer,
        # A truncated answer is broken even if the right words are in it.
        "correct": not result.truncated and is_correct(question, result.answer),
        "escalate": should_escalate(
            result, grounded, max(d["score"] for d in documents)
        ),
        "cost": estimate_cost(tier, result.input_tokens, result.output_tokens),
        "latency_ms": latency_ms,
    }


def wilson(successes: int, total: int) -> list[float]:
    """95% interval of a proportion. Unlike the textbook formula, it stays
    sensible for small samples and near 100%."""
    z, p = 1.96, successes / total
    center = p + z * z / (2 * total)
    margin = z * (p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5
    scale = 1 + z * z / total
    return [(center - margin) / scale, (center + margin) / scale]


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
        correct = sum(row[t[-1]]["correct"] for row, t in used)
        report.append(
            {
                "strategy": strategy,
                "accuracy": correct / len(rows),
                "accuracy_ci": wilson(correct, len(rows)),
                "cost": sum(row[tier]["cost"] for row, t in used for tier in t),
                "mean_latency_ms": sum(
                    row[tier]["latency_ms"] for row, t in used for tier in t
                )
                / len(rows),
                "large_share": sum("large" in t for _, t in used) / len(rows),
            }
        )
    return report
