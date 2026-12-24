"""Uploading files. The PDFs are written by hand to avoid another dependency."""

import io
import zipfile

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter

from app.config import settings
from app.knowledge import extract
from app.knowledge.ingest import ingest_directory
from tests.test_cache import ask


def pdf(*lines, password=None) -> bytes:
    text = " ".join(f"({line}) Tj T*" for line in lines)
    stream = f"BT /F1 12 Tf 14 TL 72 720 Td {text} ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    body, offsets = b"%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += b"%d 0 obj%s endobj\n" % (number, content)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    body += b"xref\n0 6\n0000000000 65535 f \n%strailer<</Size 6/Root 1 0 R>>\n" % table
    body += b"startxref\n%d\n%%%%EOF" % body.index(b"xref\n0 6")
    if password is None:
        return body
    writer, output = PdfWriter(PdfReader(io.BytesIO(body))), io.BytesIO()
    writer.encrypt(password, "owner", algorithm="AES-256")
    writer.write(output)
    return output.getvalue()


def docx() -> bytes:
    document, output = Document(), io.BytesIO()
    document.add_paragraph("Before the table.")
    table = document.add_table(rows=2, cols=2)
    for cell, text in zip(
        [c for row in table.rows for c in row.cells], ["Role", "Days", "Manager", "30"],
        strict=True,
    ):
        cell.text = text
    document.add_paragraph("After the table.")
    document.save(output)
    return output.getvalue()


def upload(client, name, content, **form):
    return client.post("/v1/documents/upload", files={"file": (name, content)}, data=form)


VACATION_PDF = pdf(
    "Full-time employees receive 25 days of paid vaca-",
    "tion per calendar year.",
)


def test_uploaded_pdf_answers_questions(client):
    response = upload(client, "Policy.PDF", VACATION_PDF)
    assert response.json() == {"document": "Policy.PDF", "chunks": 1, "status": "created"}
    source = ask(client)["sources"][0]
    assert source["document"] == "Policy.PDF"
    assert "25 days of paid vacation per calendar" in source["text"]
    assert upload(client, "Policy.PDF", VACATION_PDF).json()["status"] == "unchanged"


def test_word_tables_are_read_in_place():
    text = extract.extract_text("a.docx", docx())
    assert text.split("\n") == [
        "Before the table.", "Role | Days.", "Manager | 30.", "After the table."
    ]


def test_pdf_that_only_restricts_printing_is_readable():
    assert "25 days" in extract.extract_text("a.pdf", pdf("25 days", password=""))


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("a.pdf", pdf("secret", password="x"), "password"),
        ("a.pdf", pdf(), "scan"),
        ("a.pdf", b"hello", "damaged"),
        ("a.docx", b"hello", "damaged"),
        ("a.doc", b"hello", ".docx"),
        ("a.exe", b"hello", "Only PDF"),
        ("a.txt", b"\x00\x01", "not a text file"),
        ("a.txt", b"  \n", "no text"),
    ],
)
def test_unusable_files_are_explained(client, name, content, message):
    response = upload(client, name, content)
    assert response.status_code == 422 and message in response.json()["detail"]
    assert client.get("/v1/documents").json() == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_encodings(encoding):
    assert extract.extract_text("a.txt", "Café 5 €".encode(encoding)) == "Café 5 €"


def test_size_limits(client, monkeypatch):
    monkeypatch.setattr(settings, "max_document_chars", 10)
    assert upload(client, "a.pdf", VACATION_PDF).status_code == 413
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert upload(client, "a.txt", b"short").status_code == 413


def test_zip_bomb_is_refused(monkeypatch):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * 1_000_000)
    monkeypatch.setattr(extract, "MAX_UNPACKED_BYTES", 500_000)
    with pytest.raises(extract.DocumentTooLarge):
        extract.extract_text("a.docx", output.getvalue())


def test_path_is_removed_and_tenant_respected(client):
    assert upload(client, "..\\x/v.pdf", VACATION_PDF, tenant_id="b").status_code == 200
    assert client.get("/v1/documents").json() == []
    documents = client.get("/v1/documents", params={"tenant_id": "b"}).json()
    assert documents[0]["document"] == "v.pdf"


def test_a_bad_file_does_not_stop_the_directory(client, tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"broken")
    (tmp_path / "b.docx").write_bytes(docx())
    statuses = [r["status"] for r in ingest_directory(str(tmp_path), "default")]
    assert statuses == ["skipped", "created"]
