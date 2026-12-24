"""Keyword vectors for BM25 search, stored in Qdrant next to the embeddings.

Embeddings capture meaning but blur names, codes and figures. Keywords are the
opposite. Qdrant multiplies the weights below by each word's rarity (IDF).
"""

import re
import zlib
from collections import Counter

from py_rust_stemmers import SnowballStemmer
from qdrant_client.models import SparseVector

from app.config import settings

K1, B = 1.2, 0.75
CHARS_PER_TERM = 12  # measured on Wikipedia text, filler words not counted

STOPWORDS = frozenset(
    """a an and any are as at be been but by can could did do does for from had
    has have how i if in into is it its may me might must my no not of on or our
    shall she he should so such than that the their them then there these they
    this those to us was we were what when where which who whom whose why will
    with would you your about also only according based context provided
    answer question""".split()
)

_stemmer = SnowballStemmer("english")


def terms(text: str) -> list[str]:
    """Words without filler, reduced to their stem: "Receipts" becomes "receipt"."""
    words = re.findall(r"\w+", text.lower())
    return _stemmer.stem_words([w for w in words if w not in STOPWORDS])


def _counts(text: str) -> Counter:
    # A stable hash serves as the word's position in the sparse vector.
    return Counter(zlib.crc32(term.encode()) for term in terms(text))


def document_vector(text: str) -> SparseVector:
    counts = _counts(text)
    average = settings.chunk_size / CHARS_PER_TERM
    norm = K1 * (1 - B + B * sum(counts.values()) / average)
    return SparseVector(
        indices=list(counts),
        values=[tf * (K1 + 1) / (tf + norm) for tf in counts.values()],
    )


def query_vector(text: str) -> SparseVector:
    words = list(_counts(text))
    return SparseVector(indices=words, values=[1.0] * len(words))
