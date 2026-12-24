"""Find the right cache similarity threshold for your embedding model.

    python scripts/benchmark.py [--pairs data/eval/cache_pairs.json]
"""

import argparse
import json
import os
from pathlib import Path

import _local  # noqa: F401

os.environ["QDRANT_URL"] = ":memory:"

from app.config import settings  # noqa: E402
from evaluation.experiments import sweep_cache_threshold  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="data/eval/cache_pairs.json")
    parser.add_argument("--verbose", action="store_true", help="print every pair")
    args = parser.parse_args()
    result = sweep_cache_threshold(
        json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    )
    if args.verbose:
        for p in sorted(result["pairs"], key=lambda p: -p["score"]):
            kind = "same" if p["equivalent"] else "DIFF"
            guard = "" if p["guard"] else "  [blocked by guard]"
            print(f"{p['score']:.3f} {kind}  {p['a']} | {p['b']}{guard}")
        print()
    print(f"embedding model: {settings.embedding_model}")
    print(f"{'threshold':>9}{'hit rate':>10}{'false hits':>12}{'without guard':>15}")
    for row in result["table"]:
        print(
            f"{row['threshold']:>9.2f}{row['hit_rate']:>10.0%}"
            f"{row['false_hits']:>12}{row['false_hits_without_guard']:>15}"
        )
