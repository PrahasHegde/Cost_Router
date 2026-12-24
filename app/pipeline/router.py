"""First routing step: send obviously hard questions straight to the large model.

Hand-written rules add up to a difficulty score. They catch comparisons and
calculations but cannot tell easy from hard among plain factual questions (see
docs/evaluation.md), so the verifier checks the small model's answer afterwards.
"""

import re
from dataclasses import asdict, dataclass

from app.config import settings


@dataclass
class QueryFeatures:
    words: int
    clauses: int
    question_type: str
    retrieval_top_score: float
    retrieval_mean_score: float
    retrieved_chunks: int
    context_chars: int


@dataclass
class RouteDecision:
    route: str
    score: float
    reason: str


COMPARISON = re.compile(
    r"\b(compare|comparison|differences?|differ|versus|vs|better|pros and cons|"
    r"how much (more|less)|how many (more|fewer))\b"
)
REASONING = re.compile(
    r"\b(calculate|compute|derive|step by step|how much would|total|summari[sz]e|"
    r"recommend|analy[sz]e|evaluate|implications?)\b"
)

# Order matters: it defines the coefficient order of trained models.
NUMERIC_FEATURES = [
    "words",
    "clauses",
    "retrieval_top_score",
    "retrieval_mean_score",
    "retrieved_chunks",
    "context_chars",
]
QUESTION_TYPES = ["fact", "explanation", "comparison", "reasoning", "other"]


def classify(query: str) -> str:
    # Comparison and reasoning first: "What is the difference between..."
    # starts like a fact question but is not one.
    query = query.lower().strip()
    if COMPARISON.search(query):
        return "comparison"
    # A figure in the question ("a 6 hour flight") usually means that a rule has
    # to be applied to it, which small models are bad at. Years are just labels.
    if REASONING.search(query) or re.search(r"\d", re.sub(r"\b(19|20)\d\d\b", "", query)):
        return "reasoning"
    if query.startswith(("how many ", "how much ", "how long ", "how often ", "how far ")):
        return "fact"
    if query.startswith(("how ", "why ", "explain ")):
        return "explanation"
    if query.startswith(("what ", "who ", "when ", "where ", "which ")):
        return "fact"
    return "other"


def vectorize(features: QueryFeatures) -> list[float]:
    values = asdict(features)
    return [float(values[name]) for name in NUMERIC_FEATURES] + [
        float(features.question_type == kind) for kind in QUESTION_TYPES
    ]


class CostAwareRouter:
    def features(self, query: str, documents: list[dict]) -> QueryFeatures:
        scores = [d["score"] for d in documents]
        clauses = re.findall(r"\b(and|but|because|while|versus|vs)\b", query.lower())
        return QueryFeatures(
            words=len(query.split()),
            clauses=len(clauses),
            question_type=classify(query),
            retrieval_top_score=max(scores, default=0.0),
            retrieval_mean_score=sum(scores) / len(scores) if scores else 0.0,
            retrieved_chunks=len(documents),
            context_chars=sum(len(d["text"]) for d in documents),
        )

    def decide(
        self, features: QueryFeatures, budget_exhausted: bool = False
    ) -> RouteDecision:
        score, reasons = self._heuristic(features)
        if budget_exhausted:
            return RouteDecision("small", score, "budget_exhausted")
        route = "large" if score >= settings.router_threshold else "small"
        return RouteDecision(route, score, ";".join(reasons) or "low_complexity")

    def _heuristic(self, f: QueryFeatures) -> tuple[float, list[str]]:
        rules = [
            (f.words > 30, 0.25, "long_query"),
            (f.words > 60, 0.25, "very_long_query"),
            (f.clauses >= 2, 0.25, "multi_clause"),
            (f.question_type == "comparison", 0.5, "comparison"),
            (f.question_type == "reasoning", 0.5, "reasoning"),
            (f.question_type == "explanation", 0.125, "explanation"),
            (f.context_chars > 3000, 0.125, "large_context"),
            (
                f.retrieved_chunks > 0
                and f.retrieval_top_score < settings.retrieval_min_score + 0.08,
                0.25,
                "weak_retrieval",
            ),
        ]
        fired = [(weight, name) for condition, weight, name in rules if condition]
        return min(1.0, sum(w for w, _ in fired)), [name for _, name in fired]


router = CostAwareRouter()
