from dataclasses import dataclass

from pathlib import Path

import re


@dataclass
class Chunk:

    chunk_id: str

    document: str

    text: str


def normalize(text: str) -> str:

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


def chunk_text(
    text: str,
    size: int = 800,
    overlap: int = 120,
) -> list[str]:

    text = normalize(text)

    if not text:

        return []

    if overlap >= size:

        raise ValueError(
            "overlap must be smaller than size"
        )

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            len(text),
            start + size,
        )

        chunks.append(
            text[start:end]
        )

        if end == len(text):

            break

        start = end - overlap

    return chunks


def load_chunks(
    directory: str,
    size: int,
    overlap: int,
) -> list[Chunk]:

    results = []

    for path in sorted(
        Path(directory).glob("*.txt")
    ):

        text = path.read_text(
            encoding="utf-8"
        )

        chunks = chunk_text(
            text,
            size,
            overlap,
        )

        for index, chunk in enumerate(chunks):

            results.append(

                Chunk(

                    chunk_id=(
                        f"{path.stem}-{index}"
                    ),

                    document=path.name,

                    text=chunk,
                )
            )

    return results