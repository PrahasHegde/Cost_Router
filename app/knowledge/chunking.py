import re


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _boundary(text: str, start: int, end: int) -> int:
    """Best place to cut at or before `end`: a sentence end, else a space."""
    earliest = start + (end - start) // 2
    for match in reversed(list(re.finditer(r"[.!?]\s", text[earliest:end]))):
        return earliest + match.end()
    space = text.rfind(" ", earliest, end)
    return space + 1 if space != -1 else end


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into chunks of at most `size` characters.

    Chunks end on a sentence or word boundary where possible, and each one
    repeats roughly the last `overlap` characters of the previous one.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = normalize(text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            end = _boundary(text, start, end)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        next_start = max(end - overlap, start + 1)
        # Do not begin in the middle of a word.
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks
