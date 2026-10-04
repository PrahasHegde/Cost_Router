from app.router import CostAwareRouter


def test_simple_query():

    router = CostAwareRouter()

    features = router.features(

        "What is our vacation policy?",

        [
            {
                "score": 0.9,
                "text": "vacation policy",
            }
        ],
    )

    decision = router.decide(
        features
    )

    assert decision.route == "small"


def test_complex_query():

    router = CostAwareRouter()

    features = router.features(

        """
        Compare our vacation policy
        versus our remote work policy
        and explain the differences.
        """,

        [
            {
                "score": 0.7,
                "text": "vacation",
            },
            {
                "score": 0.65,
                "text": "remote",
            },
            {
                "score": 0.60,
                "text": "policy",
            },
            {
                "score": 0.55,
                "text": "benefits",
            },
        ],
    )

    decision = router.decide(
        features
    )

    assert decision.route == "large"