"""Answer questions with both models from .env and compare routing strategies.

    python scripts/run_experiment.py                  the 65 policy questions
    python scripts/run_experiment.py --squad 30       SQuAD questions, which are harder
    python scripts/run_experiment.py --documents my_docs --questions my_questions.json

Answers are kept in var/experiment_answers.jsonl. When a hosted model reaches its
daily limit, repeat the command the next day: it continues where it stopped.
"""

import argparse
import json
import os
from pathlib import Path

import _local  # noqa: F401

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--questions",
        nargs="+",
        default=["data/eval/questions.json", "data/eval/holdout.json"],
    )
    parser.add_argument("--documents", default="data/documents")
    parser.add_argument("--squad", type=int, metavar="N", help="use N SQuAD questions")
    parser.add_argument("--output", default="var/experiment.json")
    args = parser.parse_args()

    # A separate index, so that your own data is neither used nor changed. The
    # SQuAD one is kept, because building it takes a minute.
    study = _local.ROOT / "var" / "study"
    study.mkdir(parents=True, exist_ok=True)
    os.environ["QDRANT_URL"] = str(study / "index") if args.squad else ":memory:"
    os.environ["POSTGRES_URL"] = f"sqlite:///{(study / 'eval.sqlite').as_posix()}"

    from app.config import settings
    from app.infra.startup import prepare_storage
    from app.infra.vector_store import vector_store
    from app.knowledge.ingest import index_document, ingest_directory
    from evaluation import evaluator, public_datasets
    from evaluation.experiments import compare_strategies, run_both_tiers

    prepare_storage()
    if args.squad:
        documents, questions = public_datasets.squad()
        for name, text in documents.items():
            index_document("eval", name, text)
        questions = questions[: args.squad]  # they are in random order
        is_correct = public_datasets.is_correct
    else:
        ingest_directory(args.documents, "eval")
        questions = [q for path in args.questions for q in evaluator.load_questions(path)]
        is_correct = evaluator.is_correct
    rows = run_both_tiers(questions, "eval", is_correct)
    vector_store.client.close()
    if not rows:
        raise SystemExit("No question has been answered by both models yet.")
    report = compare_strategies(rows)
    Path(args.output).write_text(
        json.dumps(
            {
                "small_model": settings.small_model,
                "large_model": settings.large_model,
                "strategies": report,
                "rows": rows,
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nsmall={settings.small_model}  large={settings.large_model}")
    print(f"questions={len(rows)}")
    recalls = [r["source_recall"] for r in rows if r["source_recall"] is not None]
    if recalls:
        print(f"retrieval recall={sum(recalls) / len(recalls):.0%}")
    baseline = next(r["cost"] for r in report if r["strategy"] == "always large")
    print(f"\n{'strategy':<22}{'accuracy':>9}{'95% interval':>15}{'cost':>7}{'latency':>10}")
    for r in report:
        low, high = r["accuracy_ci"]
        print(
            f"{r['strategy']:<22}{r['accuracy']:>9.0%}{f'{low:.0%} to {high:.0%}':>15}"
            f"{r['cost'] / baseline:>7.0%}{r['mean_latency_ms']:>8.0f}ms"
        )
