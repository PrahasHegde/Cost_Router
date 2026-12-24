"""Turn the collected answers into tables and figures.

    python -m evaluation.analyze

Reads var/study/, writes docs/figures/*.png and docs/results.json. Runs in
seconds and never calls a model. Every learned component is scored on
out-of-fold predictions, with whole articles held out.
"""

import json
from pathlib import Path

import evaluation.local_models  # noqa: F401  # isort: skip
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

from app.config import settings
from app.pipeline.cost import estimate_cost
from app.pipeline.generator import build_context
from app.pipeline.quality import groundedness, is_abstention, same_intent
from app.pipeline.router import CostAwareRouter, vectorize
from app.pipeline.verifier import answer_features
from evaluation.public_datasets import STUDY, answers_file
from evaluation.training import cross_validate

FIGURES = Path("docs/figures")
BOOTSTRAPS = 5000
SMALL_MODELS = ("qwen3:0.6b", "qwen3:1.7b")
BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#008a17", "#8a8a8a", "#191919"


def read_jsonl(name: str) -> dict[str, dict]:
    lines = (STUDY / name).read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def load(small_model: str = settings.small_model) -> dict:
    questions = json.loads((STUDY / "questions.json").read_text(encoding="utf-8"))
    small = read_jsonl(answers_file(small_model).name)
    large = read_jsonl(answers_file(settings.large_model).name)
    questions = [q for q in questions if q["id"] in small and q["id"] in large]
    s, b = [small[q["id"]] for q in questions], [large[q["id"]] for q in questions]
    router = CostAwareRouter()
    features = [router.features(q["question"], q["documents"]) for q in questions]
    grounded = [
        groundedness(a["answer"], build_context(q["documents"]), q["question"])
        for q, a in zip(questions, s, strict=True)
    ]

    def column(rows, key):
        return np.array([row[key] for row in rows])

    def cost(tier, rows):
        return np.array(
            [estimate_cost(tier, r["input_tokens"], r["output_tokens"]) for r in rows]
        )

    return {
        "questions": questions,
        "small_answers": s,
        "large_answers": b,
        "unanswerable": column(questions, "unanswerable"),
        "context_ok": column(questions, "context_has_answer"),
        "top_score": np.array([f.retrieval_top_score for f in features]),
        "articles": column(questions, "article"),
        "small_ok": column(s, "correct"),
        "large_ok": column(b, "correct"),
        "small_cost": cost("small", s),
        "large_cost": cost("large", b),
        "small_ms": column(s, "latency_ms"),
        "large_ms": column(b, "latency_ms"),
        "abstained": np.array([is_abstention(a["answer"]) for a in s]),
        "grounded": np.array(grounded),
        "rules_large": np.array([router.decide(f).route == "large" for f in features]),
        "before": np.array([vectorize(f) for f in features]),
        "after": np.array(
            [
                answer_features(a["logprobs"], g, a["answer"], f.retrieval_top_score)
                for a, g, f in zip(s, grounded, features, strict=True)
            ]
        ),
    }


# --- Strategies: which questions go straight to large, which escalate --------
def outcome(d: dict, direct: np.ndarray, escalate: np.ndarray) -> dict:
    """Per-question correctness, cost and latency of one strategy."""
    escalate = escalate & ~direct
    use_large = direct | escalate
    small_runs = ~direct
    return {
        "ok": np.where(use_large, d["large_ok"], d["small_ok"]).astype(float),
        "cost": small_runs * d["small_cost"] + use_large * d["large_cost"],
        "ms": small_runs * d["small_ms"] + use_large * d["large_ms"],
        "large": use_large.astype(float),
    }


def summarize(result: dict, reference: dict, rng) -> dict:
    n = len(result["ok"])
    picks = rng.integers(0, n, (BOOTSTRAPS, n))
    difference = (result["ok"] - reference["ok"])[picks].mean(axis=1)
    accuracy = result["ok"][picks].mean(axis=1)
    cost = result["cost"][picks].sum(axis=1) / reference["cost"][picks].sum(axis=1)

    def interval(values):
        return [float(v) for v in np.percentile(values, [2.5, 97.5])]

    return {
        "accuracy": float(result["ok"].mean()),
        "accuracy_ci": interval(accuracy),
        "vs_large": float((result["ok"] - reference["ok"]).mean()),
        "vs_large_ci": interval(difference),
        "relative_cost": float(result["cost"].sum() / reference["cost"].sum()),
        "relative_cost_ci": interval(cost),
        "median_ms": float(np.median(result["ms"])),
        "large_share": float(result["large"].mean()),
    }


def threshold_curve(d: dict, scores: np.ndarray, cascade: bool) -> np.ndarray:
    never = np.zeros(len(scores), bool)
    points = []
    for threshold in [*np.unique(scores), 1.1]:
        chosen = scores >= threshold
        r = outcome(d, never, chosen) if cascade else outcome(d, chosen, never)
        points.append((r["cost"].sum() / d["large_cost"].sum(), r["ok"].mean()))
    return np.array(points)


def routing_study(d: dict, figures: bool) -> dict:
    rng = np.random.default_rng(0)
    never = np.zeros(len(d["small_ok"]), bool)
    gain = ~d["small_ok"] & d["large_ok"]
    before = cross_validate(d["before"], gain, d["articles"])
    after = cross_validate(d["after"], gain, d["articles"])
    rules_escalate = d["abstained"] | (d["grounded"] < settings.min_groundedness)

    outcomes = {
        "Always small": outcome(d, never, never),
        "Always large": outcome(d, ~never, never),
        "Rules only": outcome(d, d["rules_large"], rules_escalate),
        **{
            f"Verifier, threshold {t:.2f}": outcome(d, never, after >= t)
            for t in (0.15, 0.25, 0.35)
        },
        "Oracle": outcome(d, gain, never),
    }
    reference = outcomes["Always large"]
    table = {name: summarize(r, reference, rng) for name, r in outcomes.items()}
    if figures:
        figure_cost_quality(d, table, before, after)
        figure_calibration(gain, after)
        figure_price_ratio(d, after)

    only_small = int((d["small_ok"] & ~d["large_ok"]).sum())
    only_large = int(gain.sum())
    return {
        "questions": len(gain),
        "strategies": table,
        "contingency": {
            "both_right": int((d["small_ok"] & d["large_ok"]).sum()),
            "only_small_right": only_small,
            "only_large_right": only_large,
            "both_wrong": int((~d["small_ok"] & ~d["large_ok"]).sum()),
            "mcnemar_p": float(binomtest(only_small, only_small + only_large).pvalue),
        },
        "auc_predicting_gain": {
            "rules": auc(gain, d["rules_large"]),
            "groundedness": auc(gain, -d["grounded"]),
            "mean token log probability": auc(gain, -d["after"][:, 0]),
            "lowest token log probability": auc(gain, -d["after"][:, 1]),
            "learned router, before answering": auc(gain, before),
            "learned verifier, after answering": auc(gain, after),
        },
        "errors": errors(d),
    }


def auc(label, score) -> float:
    return float(roc_auc_score(label, score))


def errors(d: dict) -> dict:
    """Why answers are wrong, per model."""
    result = {}
    for tier in ("small", "large"):
        ok = d[f"{tier}_ok"]
        abstained = np.array([is_abstention(a["answer"]) for a in d[f"{tier}_answers"]])
        answerable = ~d["unanswerable"]
        result[tier] = {
            "accuracy_answerable": float(ok[answerable].mean()),
            "accuracy_unanswerable": float(ok[~answerable].mean()),
            "answered_an_unanswerable_question": int((~ok & ~answerable).sum()),
            "retrieval_missed_the_answer": int((~ok & answerable & ~d["context_ok"]).sum()),
            "declined_although_answer_was_there": int(
                (~ok & answerable & d["context_ok"] & abstained).sum()
            ),
            "wrong_answer_from_the_right_context": int(
                (~ok & answerable & d["context_ok"] & ~abstained).sum()
            ),
        }
    return result


# --- Semantic cache ----------------------------------------------------------
def cache_study() -> dict:
    judged = {tier: read_jsonl(f"judge_{tier}.jsonl") for tier in ("small", "large")}
    result, curves = {}, {}
    for name in ("quora", "paws"):
        rows = json.loads((STUDY / f"{name}.json").read_text(encoding="utf-8"))
        rows = rows if name == "quora" else rows[:300]
        same = np.array([r["equivalent"] for r in rows])
        score = np.array([r["score"] for r in rows])
        checks = {
            "Similarity only": np.ones(len(rows), bool),
            "+ intent guard": np.array([same_intent(r["a"], r["b"]) for r in rows]),
        }
        for tier in ("small", "large"):
            verdict = np.array(
                [
                    judged[tier].get(f"{name}-{i}", {"accepted": False})["accepted"]
                    for i in range(len(rows))
                ]
            )
            checks[f"+ guard + {tier} judge"] = checks["+ intent guard"] & verdict
        table = []
        for check, passed in checks.items():
            points = []
            for threshold in np.arange(0.80, 0.991, 0.01):
                hit = passed & (score >= threshold - 1e-9)
                true, false = int((hit & same).sum()), int((hit & ~same).sum())
                points.append(
                    {
                        "check": check,
                        "threshold": round(float(threshold), 2),
                        "hit_rate": true / int(same.sum()),
                        "false_hits": false,
                        "false_hit_rate": false / int((~same).sum()),
                        "precision": true / max(1, true + false),
                    }
                )
            table += points
            if name == "quora":
                curves[check] = points
        result[name] = {
            "pairs": len(rows),
            "equivalent": int(same.sum()),
            "average_precision_of_similarity": float(average_precision_score(same, score)),
            "table": [r for r in table if r["threshold"] in (0.8, 0.85, 0.9, 0.95)],
        }
    figure_cache(curves)
    result["judge_median_ms"] = {
        tier: float(np.median([r["latency_ms"] for r in rows.values()]))
        for tier, rows in judged.items()
    }
    result["judge_mean_cost"] = {
        tier: float(
            np.mean(
                [
                    estimate_cost(tier, r["input_tokens"], r["output_tokens"])
                    for r in rows.values()
                ]
            )
        )
        for tier, rows in judged.items()
    }
    return result


# --- Figures -----------------------------------------------------------------
def style(axis, title: str, x: str, y: str) -> None:
    axis.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    axis.set_xlabel(x)
    axis.set_ylabel(y)
    axis.grid(color="#e3e3e1", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close(figure)


def percent(axis, *names: str) -> None:
    for name in names:
        target = getattr(axis, f"{name}axis")
        target.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        low, high = target.get_view_interval()
        step = 0.05 if high - low < 0.4 else 0.1 if high - low < 0.7 else 0.2
        target.set_major_locator(matplotlib.ticker.MultipleLocator(step))


def figure_cost_quality(d, table, before, after) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    small, large = table["Always small"], table["Always large"]
    axis.plot(
        [small["relative_cost"], 1], [small["accuracy"], large["accuracy"]],
        color=GREY, linewidth=1.5, linestyle=(0, (6, 4)), label="Random choice of model",
    )
    for scores, cascade, color, label in (
        (before, False, ORANGE, "Learned router, decides before answering"),
        (after, True, BLUE, "Learned verifier, checks the small answer"),
    ):
        curve = threshold_curve(d, scores, cascade)
        axis.plot(curve[:, 0], curve[:, 1], color=color, linewidth=2, label=label)
    marks = {
        "Always small": (8, -14), "Always large": (-78, 10), "Rules only": (8, -14),
        "Oracle": (8, 4),
    }
    for name, offset in marks.items():
        row = table[name]
        axis.plot(row["relative_cost"], row["accuracy"], "o", color=INK, markersize=8,
                  markeredgecolor="white", markeredgewidth=2)
        axis.annotate(name, (row["relative_cost"], row["accuracy"]), offset,
                      textcoords="offset points", color=INK)
    style(axis, "Cost against quality on 500 SQuAD 2.0 questions",
          "Cost relative to always using the large model", "Correct answers")
    percent(axis, "x", "y")
    axis.legend(frameon=False, loc="lower right")
    save(figure, "cost_quality.png")


def figure_calibration(gain, after) -> None:
    """Is the predicted probability right? Reliability in five equal groups."""
    groups = np.array_split(np.argsort(after), 5)
    predicted = [after[g].mean() for g in groups]
    observed = [gain[g].mean() for g in groups]
    errors = [
        1.96 * np.sqrt(p * (1 - p) / len(g))
        for p, g in zip(observed, groups, strict=True)
    ]
    figure, axis = plt.subplots(figsize=(6, 5))
    top = max(*predicted, *observed) + 0.12
    axis.plot([0, top], [0, top], color=GREY, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.errorbar(predicted, observed, yerr=errors, color=BLUE, marker="o", markersize=8,
                  linewidth=2, elinewidth=1.2)
    style(axis, "Verifier calibration, out of fold",
          "Predicted chance that the large model fixes the answer", "Observed share")
    percent(axis, "x", "y")
    save(figure, "calibration.png")


def figure_price_ratio(d, after) -> None:
    """The verifier's cost if the large model were 2 to 50 times the price."""
    ratios = np.geomspace(2, 50, 40)
    current = settings.large_input_cost_per_1k / settings.small_input_cost_per_1k
    figure, axis = plt.subplots(figsize=(8, 5))
    for threshold, color in ((0.15, GREEN), (0.25, BLUE), (0.35, ORANGE)):
        escalated = after >= threshold
        accuracy = np.where(escalated, d["large_ok"], d["small_ok"]).mean()
        relative = [
            (d["small_cost"].sum() * current / ratio + d["large_cost"][escalated].sum())
            / d["large_cost"].sum()
            for ratio in ratios
        ]
        axis.plot(ratios, relative, color=color, linewidth=2,
                  label=f"Threshold {threshold:.2f}: {accuracy:.0%} correct")
    axis.axhline(1, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.annotate(f"Always large: {d['large_ok'].mean():.0%} correct", (50, 1), (0, 6),
                  textcoords="offset points", ha="right", color=INK)
    axis.set_xscale("log")
    axis.set_xticks([2, 4, 10, 20, 50], ["2x", "4x", "10x", "20x", "50x"])
    axis.minorticks_off()
    axis.set_ylim(0, 1.45)
    style(axis, "Routing pays off when the models differ enough in price",
          "Price of the large model relative to the small one",
          "Cost relative to always large")
    percent(axis, "y")
    axis.legend(frameon=False, loc="upper right")
    save(figure, "price_ratio.png")


def figure_cache(curves) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    colors = dict(zip(curves, (GREY, ORANGE, GREEN, BLUE), strict=True))
    for check, points in curves.items():
        axis.plot([p["hit_rate"] for p in points], [p["precision"] for p in points],
                  color=colors[check], linewidth=2, label=check)
        mark = next(p for p in points if p["threshold"] == 0.9)
        axis.plot(mark["hit_rate"], mark["precision"], "o", color=colors[check],
                  markersize=8, markeredgecolor="white", markeredgewidth=2)
    style(axis, "Semantic cache on 2,000 Quora question pairs (dots: threshold 0.90)",
          "Duplicates recognised", "Hits that are really duplicates")
    percent(axis, "x", "y")
    axis.legend(frameon=False, loc="lower left")
    save(figure, "cache_precision.png")


def main() -> None:
    routing = {
        model: routing_study(load(model), figures=model == settings.small_model)
        for model in SMALL_MODELS
    }
    results = {"routing": routing, "cache": cache_study()}
    Path("docs/results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
