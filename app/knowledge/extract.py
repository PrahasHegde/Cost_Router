"""Read the text out of uploaded files."""

import io
import logging
import re
import zipfile
from pathlib import PurePath

from app.config import settings

log = logging.getLogger(__name__)

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}
MAX_PAGES = 2000
# A .docx is a zip archive: a few kilobytes can unpack to gigabytes.
MAX_UNPACKED_BYTES = 200_000_000


class UnreadableDocument(ValueError):
    """The file cannot be used. The message is meant for the user."""


class DocumentTooLarge(UnreadableDocument):
    pass


def extract_text(name: str, content: bytes) -> str:
    kind = PurePath(name).suffix.lower()
    if kind == ".doc":
        raise UnreadableDocument("Old .doc files are not supported. Save it as .docx.")
    if kind not in SUPPORTED:
        raise UnreadableDocument("Only PDF, Word (.docx), .txt and .md files are supported")
    read = {".pdf": _pdf, ".docx": _docx}.get(kind, _plain)
    try:
        text = read(content)
    except UnreadableDocument:
        raise
    except Exception as exc:  # the libraries raise many kinds for broken files
        log.warning("could not read %s: %r", name, exc)
        raise UnreadableDocument("The file is damaged or not what its name says") from exc
    # Broken fonts yield characters that cannot be stored.
    text = text.replace("\0", "").encode("utf-8", "ignore").decode("utf-8")
    if not text.strip():
        raise UnreadableDocument(
            "No text found. It may be a scan, which needs text recognition (OCR) first."
            if kind == ".pdf"
            else "The document contains no text"
        )
    _check_length(len(text))
    return text


def _check_length(characters: int) -> None:
    if characters > settings.max_document_chars:
        raise DocumentTooLarge(
            f"The document has more than {settings.max_document_chars:,} characters"
        )


def _plain(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    if b"\0" in content:
        raise UnreadableDocument("This is not a text file")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", "replace")  # older Windows programs


def _pdf(content: bytes) -> str:
    from pypdf import PdfReader  # imported here to keep the start-up fast

    reader = PdfReader(io.BytesIO(content))
    # Many PDFs are encrypted without a password, only to restrict printing.
    if reader.is_encrypted and not reader.decrypt(""):
        raise UnreadableDocument("The PDF is protected by a password")
    if len(reader.pages) > MAX_PAGES:
        raise DocumentTooLarge(f"The PDF has more than {MAX_PAGES} pages")
    pages, characters = [], 0
    for page in reader.pages:
        text = page.extract_text()
        characters += len(text)
        _check_length(characters)
        pages.append(text)
    # Join words that were divided at the end of a line.
    return re.sub(r"([a-z])-\n([a-z])", r"\1\2", "\n\n".join(pages))


def _docx(content: bytes) -> str:
    from docx import Document
    from docx.table import Table

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_UNPACKED_BYTES:
            raise DocumentTooLarge("The document is too large")

    def read(container) -> list[str]:
        """Paragraphs and tables in the order in which they appear."""
        parts = []
        for block in container.iter_inner_content():
            if not isinstance(block, Table):
                parts.append(block.text)
                continue
            for row in block.rows:
                cells = []
                for cell in row.cells:
                    text = " ".join(" ".join(read(cell)).split())
                    if text and (not cells or cells[-1] != text):  # merged cells repeat
                        cells.append(text)
                # The full stop lets chunks end between rows.
                parts.append(" | ".join(cells) + "." if cells else "")
        return parts

    return "\n".join(read(Document(io.BytesIO(content))))
