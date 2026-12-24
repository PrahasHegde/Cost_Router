"""Run the models once and save everything the analysis needs.

    python -m evaluation.collect pairs     about 1 minute
    python -m evaluation.collect judge     about 5 minutes, resumable
    python -m evaluation.collect answers   about 15 minutes on a 4 GB GPU, resumable

Contexts and answers are stored too, so quality checks and routing rules can be
re-evaluated later without running a model again.
"""

import json
import os
import re
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import _local  # noqa: F401

import evaluation.local_models  # noqa: F401

OUT = ROOT / "var" / "study"
OUT.mkdir(parents=True, exist_ok=True)
os.environ["QDRANT_URL"] = str(OUT / "qdrant")
os.environ["POSTGRES_URL"] = f"sqlite:///{(OUT / 'study.sqlite').as_posix()}"


from app.config import settings
from app.infra import db  # noqa: E402
from app.infra.providers import provider  # noqa: E402
from app.infra.vector_store import vector_store  # noqa: E402
from app.knowledge.ingest import index_document  # noqa: E402
from app.pipeline.generator import build_context, generate, same_question  # noqa: E402
from app.pipeline.quality import is_abstention  # noqa: E402
from app.pipeline.retriever import retrieve  # noqa: E402
from evaluation import public_datasets
from evaluation.public_datasets import answers_file  # noqa: E402


def normalize(text: str) -> str:
    """SQuAD's official normalisation: case, punctuation, articles, spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains(text: str, golds: list[str]) -> bool:
    padded = f" {normalize(text)} "
    return any(f" {normalize(gold)} " in padded for gold in golds)


def is_correct(question: dict, answer: str) -> bool:
    if question["unanswerable"]:
        return is_abstention(answer)
    return contains(answer, question["golds"]) and not is_abstention(answer)


def collect_pairs() -> None:
    import numpy as np

    settings.embedding_on_cpu = False  # bulk work, nothing else needs the GPU
    for name, load in (("quora", public_datasets.quora), ("paws", public_datasets.paws)):
        pairs = load()
        texts = [p["a"] for p in pairs] + [p["b"] for p in pairs]
        vectors = []
        for start in range(0, len(texts), 64):
            vectors += provider.embed(texts[start : start + 64])
        matrix = np.array(vectors)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        half = len(pairs)
        scores = (matrix[:half] * matrix[half:]).sum(axis=1)
        rows = [{**p, "score": float(s)} for p, s in zip(pairs, scores, strict=True)]
        (OUT / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(name, len(rows), "pairs,", sum(p["equivalent"] for p in pairs), "equivalent")


def collect_answers() -> None:
    documents, questions = public_datasets.squad()
    db.init_db()
    vector_store.ensure_all()
    settings.embedding_on_cpu = False
    for name, text in documents.items():
        index_document("study", name, text)
    contexts = [retrieve(q["question"], "study") for q in questions]
    provider.http.post(  # give the GPU back to the chat models
        f"{settings.ollama_url}/api/embed",
        json={"model": settings.embedding_model, "input": "", "keep_alive": 0},
    )
    print(f"{len(documents)} articles, {len(questions)} questions", flush=True)
    (OUT / "questions.json").write_text(
        json.dumps(
            [
                {
                    **question,
                    "documents": docs,
                    "context_has_answer": contains(build_context(docs), question["golds"]),
                }
                for question, docs in zip(questions, contexts, strict=True)
            ]
        ),
        encoding="utf-8",
    )
    for tier in ("small", "large"):
        path = answers_file(settings.large_model if tier == "large" else settings.small_model)
        done = set()
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            done = {json.loads(line)["id"] for line in lines}
        generate("Hello", [], tier)  # load the model before timing anything
        with path.open("a", encoding="utf-8") as output:
            for number, question in enumerate(questions, 1):
                docs = contexts[number - 1]
                if question["id"] in done or not docs:
                    continue
                start = time.perf_counter()
                result = generate(question["question"], docs, tier)
                row = {
                    "id": question["id"],
                    "answer": result.answer,
                    "correct": not result.truncated and is_correct(question, result.answer),
                    "truncated": result.truncated,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "logprobs": result.logprobs,
                    "latency_ms": (time.perf_counter() - start) * 1000,
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
                if number % 100 == 0:
                    print(tier, number, flush=True)


def collect_judgements() -> None:
    """Would a model accept these pairs? Only pairs a cache might consider."""
    pairs = []
    for name in ("quora", "paws"):
        rows = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        for index, row in enumerate(rows if name == "quora" else rows[:300]):
            if row["score"] >= 0.8:
                pairs.append((f"{name}-{index}", row))
    for tier in ("small", "large"):
        path = OUT / f"judge_{tier}.jsonl"
        done = set()
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            done = {json.loads(line)["id"] for line in lines}
        same_question("a", "b", tier)  # load the model before timing anything
        with path.open("a", encoding="utf-8") as output:
            for key, pair in pairs:
                if key in done:
                    continue
                start = time.perf_counter()
                accepted, result = same_question(pair["b"], pair["a"], tier)
                row = {
                    "id": key,
                    "accepted": accepted,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "latency_ms": (time.perf_counter() - start) * 1000,
                }
                output.write(json.dumps(row) + "\n")
                output.flush()
        print(tier, len(pairs), "pairs judged", flush=True)


if __name__ == "__main__":
    steps = {"pairs": collect_pairs, "answers": collect_answers, "judge": collect_judgements}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
    vector_store.client.close()
