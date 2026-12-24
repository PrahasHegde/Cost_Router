"""Train the verifier that decides when a small answer is escalated.

    python -m evaluation.collect answers      # or collect answers to your own questions
    python scripts/train_verifier.py [--output app/pipeline/verifier.json]
"""

import argparse
import json
import sys
from pathlib import Path

import _local  # noqa: F401

import evaluation.local_models  # noqa: F401
from app.config import settings
from app.pipeline.verifier import DEFAULT_MODEL, FEATURES
from evaluation.analyze import load
from evaluation.training import NotEnoughData, fit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_MODEL))
    args = parser.parse_args()
    data = load(settings.small_model)
    gain = ~data["small_ok"] & data["large_ok"]
    try:
        model = fit(data["after"], gain, data["articles"], FEATURES)
    except NotEnoughData as exc:
        sys.exit(f"Not training: {exc}.")
    model |= {"small_model": settings.small_model, "large_model": settings.large_model}
    Path(args.output).write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.output}: {model['samples']} answers, {model['positives']} improved "
        f"by the large model, cross-validated AUC {model['cross_validated_auc']:.2f}"
    )
