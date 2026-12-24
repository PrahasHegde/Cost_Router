"""Decide whether the small model's answer is worth a second opinion.

A logistic regression estimates the probability that the large model would turn
a wrong answer into a right one. Its strongest input is how sure the small model
was of its own words, which comes for free with the answer.

evaluation/training.py trains it, docs/evaluation.md shows how well it works.
"""

import json
import logging
import math
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.infra.providers import Generation
from app.pipeline.quality import is_abstention

log = logging.getLogger(__name__)

# Order matters: it defines the coefficient order of the trained model.
FEATURES = [
    "mean_logprob",
    "min_logprob",
    "groundedness",
    "abstained",
    "log_tokens",
    "retrieval_top_score",
]
DEFAULT_MODEL = Path(__file__).with_name("verifier.json")


def answer_features(
    logprobs, grounded: float, answer: str, retrieval_top_score: float
) -> list[float]:
    return [
        sum(logprobs) / len(logprobs),
        min(logprobs),
        grounded,
        float(is_abstention(answer)),
        math.log(len(logprobs)),
        retrieval_top_score,
    ]


class Verifier:
    def __init__(self, path: str | Path = ""):
        path = Path(path or settings.verifier_model_path or DEFAULT_MODEL)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["features"] != FEATURES:
            raise ValueError(f"{path} does not match this version's features")
        self.mean, self.scale, self.coef = data["mean"], data["scale"], data["coef"]
        self.intercept = data["intercept"]
        if data["small_model"] != settings.small_model:
            log.warning(
                "the verifier was trained on %s, not %s: retrain it with "
                "scripts/train_verifier.py",
                data["small_model"],
                settings.small_model,
            )

    def predict(self, values: list[float]) -> float:
        logit = self.intercept + sum(
            coef * (value - mean) / scale
            for value, mean, scale, coef in zip(
                values, self.mean, self.scale, self.coef, strict=True
            )
        )
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, logit))))

    def score(
        self, result: Generation, grounded: float, retrieval_top_score: float
    ) -> float | None:
        """Chance that escalating helps, or None without token probabilities."""
        if not result.logprobs:
            return None
        return self.predict(
            answer_features(result.logprobs, grounded, result.answer, retrieval_top_score)
        )


@lru_cache
def get_verifier() -> Verifier:
    return Verifier()
