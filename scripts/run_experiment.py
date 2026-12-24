"""Answer the evaluation set with both models and compare routing strategies.

    python scripts/run_experiment.py [--output var/experiment.json]

Uses the models from .env. Answers are saved in var/experiment_answers.jsonl, so
a run that hits a daily rate limit can simply be repeated later.
"""

import argparse
import json
import os
from pathlib import Path

import _local  # noqa: F401

# Evaluate in a throwaway index so your own data is neither used nor changed.
os.environ["QDRANT_URL"] = ":memory:"
os.environ["POSTGRES_URL"] = f"sqlite:///{(_local.ROOT / 'var' / 'eval.sqlite').as_posix()}"

from app.config import settings  # noqa: E402
from app.infra import db  # noqa: E402
from app.infra.vector_store import vector_store  # noqa: E402
from app.knowledge.ingest import ingest_directory  # noqa: E402
from evaluation.evaluator import load_questions  # noqa: E402
from evaluation.experiments import compare_strategies, run_both_tiers  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions",
        nargs="+",
        default=["data/eval/questions.json", "data/eval/holdout.json"],
    )
    parser.add_argument("--documents", default="data/documents")
    parser.add_argument("--output", default="var/experiment.json")
    args = parser.parse_args()

    db.init_db()
    vector_store.ensure_all()
    ingest_directory(args.documents, "eval")
    questions = [q for path in args.questions for q in load_questions(path)]
    rows = run_both_tiers(questions, "eval")
    report = compare_strategies(rows)
    Path(args.output).write_text(
        json.dumps(
            {
                "small_model": settings.small_model,
                "large_model": settings.large_model,
                "strategies": report,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    recalls = [r["source_recall"] for r in rows if r["source_recall"] is not None]
    print(f"\nsmall={settings.small_model}  large={settings.large_model}")
    print(f"questions={len(rows)}  retrieval recall={sum(recalls) / len(recalls):.0%}\n")
    print(f"{'strategy':<22}{'accuracy':>9}{'cost $':>11}{'latency':>10}{'large':>8}")
    for r in report:
        print(
            f"{r['strategy']:<22}{r['accuracy']:>9.0%}{r['cost']:>11.6f}"
            f"{r['mean_latency_ms']:>8.0f}ms{r['large_share']:>8.0%}"
        )
