"""Settings of the published study, which ran on local models with Ollama.

Import this before anything from `app`. The application itself now defaults to
hosted models. Variables that are set in the shell still win.
"""

import os

LOCAL_MODELS = {
    "SMALL_PROVIDER": "ollama",
    "LARGE_PROVIDER": "ollama",
    "SMALL_MODEL": "qwen3:1.7b",
    "LARGE_MODEL": "qwen3:4b-instruct",
    "EMBEDDING_PROVIDER": "ollama",
    "EMBEDDING_MODEL": "qwen3-embedding:0.6b",
    "EMBEDDING_DIMENSION": "1024",
    "QUERY_INSTRUCTION": (
        "Instruct: Given a question, retrieve passages that answer it\nQuery: "
    ),
    "RETRIEVAL_MIN_SCORE": "0.42",
    "HYBRID_SEARCH": "false",  # added after the study
    "CACHE_JUDGE": "large",
    "GENERATION_TIMEOUT_SECONDS": "300",
    # Illustrative prices: the large model costs four times as much.
    "SMALL_INPUT_COST_PER_1K": "0.00005",
    "SMALL_OUTPUT_COST_PER_1K": "0.00010",
    "LARGE_INPUT_COST_PER_1K": "0.00020",
    "LARGE_OUTPUT_COST_PER_1K": "0.00040",
}

for _name, _value in LOCAL_MODELS.items():
    os.environ.setdefault(_name, _value)
