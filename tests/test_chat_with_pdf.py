"""Tests for chat-with-pdf."""

import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from chat_with_pdf.cli import main
from chat_with_pdf.rag import answer_question, build_index, extract_chunks_from_pdf
from chat_with_pdf.web import create_app


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in page_texts:
        c.drawString(50, 760, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_chunking_and_offline_retrieval_citations():
    pdf_bytes = _make_pdf_bytes([
        "Page one covers vacation leave policy. Employees receive 20 days of paid annual leave.",
        "Page two describes laptop encryption rules. Full disk encryption is mandatory on all devices.",
    ])
    pages, chunks = extract_chunks_from_pdf(pdf_bytes)
    assert pages == 2
    assert len(chunks) == 2

    index = build_index(pages, chunks)
    res = answer_question(index, "What is the laptop encryption rule?", provider="local")
    assert res["provider"] == "local"
    assert "[Page 2]" in res["answer"]
    assert res["citations"][0]["page"] == 2


def test_fastapi_upload_ask_and_error_cases():
    client = TestClient(create_app())

    # Invalid PDF returns 400
    bad = client.post("/api/upload", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
    assert bad.status_code == 400

    # Valid upload + ask returns cited answer
    pdf_bytes = _make_pdf_bytes([
        "Travel meals are reimbursed up to INR 1200 per day.",
        "Report security incidents to security@example.com.",
    ])
    up = client.post("/api/upload", files={"file": ("policy.pdf", pdf_bytes, "application/pdf")})
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]

    ans = client.post("/api/ask", json={"doc_id": doc_id, "question": "What is the meal limit?"})
    assert ans.status_code == 200
    assert ans.json()["citations"][0]["page"] == 1

    # Unknown doc_id returns 404
    missing = client.post("/api/ask", json={"doc_id": "nope", "question": "hi"})
    assert missing.status_code == 404


def test_gemini_provider_mocked_and_fallback(monkeypatch):
    pdf_bytes = _make_pdf_bytes(["Office hours start at 9:30 AM."])
    pages, chunks = extract_chunks_from_pdf(pdf_bytes)
    index = build_index(pages, chunks)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_open(req, timeout=20):
        assert req.headers.get("X-goog-api-key") == "test-key"
        body = {"candidates": [{"content": {"parts": [{"text": "Office hours begin at 9:30 AM [Page 1]."}]}}]}
        return FakeResp(json.dumps(body).encode("utf-8"))

    res = answer_question(index, "When do office hours start?", provider="gemini", opener=fake_open)
    assert res["provider"] == "gemini"
    assert "[Page 1]" in res["answer"]

    # Missing key triggers clean fallback without crashing
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fb = answer_question(index, "When do office hours start?", provider="gemini")
    assert fb["provider"] == "local (fallback)"
    assert "[Page 1]" in fb["answer"]


def test_cli_query_on_sample_handbook(capsys):
    sample = Path(__file__).resolve().parent.parent / "examples" / "sample_handbook.pdf"
    assert main(["--pdf", str(sample), "--question", "What is the meal reimbursement limit?"]) == 0
    out = capsys.readouterr().out
    assert "Page 2" in out
