#Cost-aware router

from dataclasses import dataclass
import re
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


class CostAwareRouter:

    def features(
        self,
        query: str,
        documents: list[dict],
    ) -> QueryFeatures:

        normalized = query.lower()

        words = len(
            query.split()
        )

        clauses = len(
            re.findall(
                r"\b(and|but|because|while|versus|vs)\b",
                normalized,
            )
        )

        if normalized.startswith(
            (
                "what ",
                "who ",
                "when ",
                "where ",
                "which ",
            )
        ):

            question_type = "fact"

        elif normalized.startswith(
            (
                "how ",
                "why ",
                "explain ",
            )
        ):

            question_type = "explanation"

        elif any(
            word in normalized
            for word in [
                "compare",
                "difference",
                "versus",
                " vs ",
            ]
        ):

            question_type = "comparison"

        elif any(
            word in normalized
            for word in [
                "calculate",
                "compute",
                "derive",
                "step by step",
            ]
        ):

            question_type = "reasoning"

        else:

            question_type = "other"

        scores = [
            d["score"]
            for d in documents
        ]

        return QueryFeatures(

            words=words,

            clauses=clauses,

            question_type=question_type,

            retrieval_top_score=(
                max(scores)
                if scores
                else 0.0
            ),

            retrieval_mean_score=(
                sum(scores) / len(scores)
                if scores
                else 0.0
            ),

            retrieved_chunks=len(
                documents
            ),

            context_chars=sum(
                len(d["text"])
                for d in documents
            ),
        )


    def decide(
        self,
        features: QueryFeatures,
    ) -> RouteDecision:

        complexity = 0.0

        reasons = []

        if features.words > 30:

            complexity += 1.0

            reasons.append(
                "long_query"
            )

        if features.words > 60:

            complexity += 1.0

            reasons.append(
                "very_long_query"
            )

        if features.clauses >= 2:

            complexity += 1.0

            reasons.append(
                "multi_clause"
            )

        if features.question_type in {
            "comparison",
            "reasoning",
        }:

            complexity += 1.5

            reasons.append(
                features.question_type
            )

        elif features.question_type == "explanation":

            complexity += 0.5

            reasons.append(
                "explanation"
            )

        if features.retrieved_chunks >= 4:

            complexity += 0.5

            reasons.append(
                "many_chunks"
            )

        if features.context_chars > 3000:

            complexity += 0.5

            reasons.append(
                "large_context"
            )

        if (
            features.retrieval_top_score
            < 0.45
        ):

            complexity += 1.0

            reasons.append(
                "weak_retrieval"
            )

        # -----------------------------------------
        # Cost-aware decision
        # -----------------------------------------

        small_cost = (
            settings.small_input_cost_per_1k
            +
            settings.small_output_cost_per_1k
        )

        large_cost = (
            settings.large_input_cost_per_1k
            +
            settings.large_output_cost_per_1k
        )

        marginal_cost = max(
            large_cost - small_cost,
            1e-9,
        )

        quality_signal = (
            settings.router_quality_weight
            *
            (complexity / 4.0)
        )

        cost_penalty = (
            settings.router_cost_weight
            *
            marginal_cost
        )

        latency_penalty = (
            settings.router_latency_weight
            *
            (
                0.5
                if complexity < 2
                else 0.1
            )
        )

        score = (
            quality_signal
            -
            cost_penalty
            -
            latency_penalty
        )

        if (
            complexity >= 2.0
            or features.retrieval_top_score < 0.35
        ):

            return RouteDecision(

                route="large",

                score=score,

                reason=(
                    ";".join(reasons)
                    or "complexity_threshold"
                ),
            )

        return RouteDecision(

            route="small",

            score=score,

            reason=(
                ";".join(reasons)
                or "low_complexity"
            ),
        )


router = CostAwareRouter()