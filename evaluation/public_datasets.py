"""Download and sample the public datasets used in the study.

- SQuAD 2.0 dev (CC BY-SA 4.0): Wikipedia questions, a third of them unanswerable
- Quora Question Pairs (GLUE validation): real user questions, duplicate or not
- PAWS (test): pairs with nearly the same words, paraphrase or not

Samples are drawn with a fixed seed. Raw data stays in var/, outside Git.
"""

import json
import random
import re
import string
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from app.pipeline.quality import is_abstention

STUDY = Path("var/study")
RAW = STUDY / "raw"
SEED = 7
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def answers_file(model: str) -> Path:
    return STUDY / f"answers_{re.sub(r'[^a-z0-9.]+', '-', model.lower())}.jsonl"


def _cached(name: str, load):
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        data = load()
        path.write_text(json.dumps(data), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _fetch(url: str, **params):
    transport = httpx.HTTPTransport(retries=3)
    with httpx.Client(transport=transport, timeout=60, follow_redirects=True) as client:
        return client.get(url, params=params).raise_for_status().json()


def squad(articles: int = 16, answerable: int = 320, unanswerable: int = 180):
    """Return ({article: text}, questions). All paragraphs of the sampled
    articles form one corpus, so retrieval has to find the right one."""
    data = _cached("squad.json", lambda: _fetch(SQUAD_URL))["data"]
    rng = random.Random(SEED)
    chosen = rng.sample(sorted(data, key=lambda a: a["title"]), articles)
    documents, pool = {}, {True: [], False: []}
    for article in chosen:
        name = article["title"] + ".txt"
        documents[name] = "\n\n".join(p["context"] for p in article["paragraphs"])
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                pool[qa["is_impossible"]].append(
                    {
                        "id": qa["id"],
                        "article": name,
                        "question": qa["question"].strip(),
                        "unanswerable": qa["is_impossible"],
                        "golds": sorted({a["text"] for a in qa["answers"]}),
                    }
                )
    questions = rng.sample(pool[False], answerable) + rng.sample(pool[True], unanswerable)
    rng.shuffle(questions)
    return documents, questions


def _pairs(name, dataset, config, split, fields, total, wanted):
    a, b, label = fields

    def load():
        pages = random.Random(SEED).sample(range(total // 100), wanted // 100)
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(
                lambda page: _fetch(
                    ROWS_URL, dataset=dataset, config=config, split=split,
                    offset=page * 100, length=100,
                )["rows"],
                pages,
            )
            return [
                {"a": r["row"][a], "b": r["row"][b], "equivalent": r["row"][label] == 1}
                for page in results
                for r in page
            ]

    return _cached(name, load)


def quora():
    fields = ("question1", "question2", "label")
    return _pairs("qqp.json", "nyu-mll/glue", "qqp", "validation", fields, 40430, 2000)


def paws():
    fields = ("sentence1", "sentence2", "label")
    return _pairs(
        "paws.json", "google-research-datasets/paws", "labeled_final", "test",
        fields, 8000, 1000,
    )


# --- Scoring answers to SQuAD questions -------------------------------------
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
