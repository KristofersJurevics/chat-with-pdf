"""FastAPI web server and minimal single-page UI for chat-with-pdf."""

import uuid
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .rag import PdfIndex, answer_question, build_index, extract_chunks_from_pdf

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>chat-with-pdf</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #0f172a; background: #f8fafc; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem; }
  button { background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 0.55rem 1rem; font-weight: 600; cursor: pointer; }
  input[type=text] { width: 100%; padding: 0.6rem; border: 1px solid #cbd5e1; border-radius: 8px; margin-bottom: 0.6rem; box-sizing: border-box; }
  .cite { background: #f1f5f9; border-left: 3px solid #2563eb; padding: 0.6rem 0.8rem; margin-top: 0.5rem; font-size: 0.9rem; }
</style>
</head>
<body>
  <h1>chat-with-pdf</h1>
  <div class="card">
    <h3>1. Upload a PDF</h3>
    <input id="file" type="file" accept="application/pdf" />
    <button onclick="upload()">Upload</button>
    <p id="status"></p>
  </div>
  <div class="card">
    <h3>2. Ask a Question</h3>
    <input id="q" type="text" placeholder="Ask something covered in the PDF..." />
    <button onclick="ask()">Ask</button>
    <div id="answer" style="margin-top:1rem;"></div>
  </div>
<script>
let docId = "";
function escapeHtml(text) {
  const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(text).replace(/[&<>"']/g, char => entities[char]);
}
function highlightExcerpt(excerpt, question) {
  const terms = new Set(question.toLowerCase().match(/[a-z0-9_]{2,}/g) || []);
  return String(excerpt).split(/([A-Za-z0-9_]+)/).map(part =>
    terms.has(part.toLowerCase()) ? `<mark>${escapeHtml(part)}</mark>` : escapeHtml(part)
  ).join("");
}
async function upload() {
  const f = document.getElementById("file").files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { document.getElementById("status").textContent = data.detail || "Upload failed"; return; }
  docId = data.doc_id;
  document.getElementById("status").textContent = `Indexed ${data.filename}: ${data.pages} pages, ${data.chunks} chunks.`;
}
async function ask() {
  if (!docId) { alert("Upload a PDF first."); return; }
  const question = document.getElementById("q").value;
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ doc_id: docId, question })
  });
  const data = await res.json();
  if (!res.ok) { document.getElementById("answer").textContent = data.detail || "Error"; return; }
  const cites = data.citations.map(c => `<div class="cite"><strong>Page ${escapeHtml(c.page)}</strong> (score ${escapeHtml(c.score)}): ${highlightExcerpt(c.excerpt, question)}...</div>`).join("");
  document.getElementById("answer").innerHTML = `<p><strong>Answer (${escapeHtml(data.provider)}):</strong> ${escapeHtml(data.answer)}</p>${cites}`;
}
</script>
</body>
</html>
"""


class AskRequest(BaseModel):
    doc_id: str
    question: str
    top_k: int = 3


def create_app() -> FastAPI:
    app = FastAPI(title="chat-with-pdf")
    store: dict[str, PdfIndex] = {}

    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTML_PAGE

    @app.post("/api/upload")
    async def upload_pdf(file: UploadFile = File(...)):
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")
        try:
            pages, chunks = extract_chunks_from_pdf(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

        doc_id = uuid.uuid4().hex[:12]
        store[doc_id] = build_index(pages, chunks)
        return {"doc_id": doc_id, "filename": file.filename or "document.pdf", "pages": pages, "chunks": len(chunks)}

    @app.post("/api/ask")
    def ask(req: AskRequest):
        index = store.get(req.doc_id)
        if not index:
            raise HTTPException(status_code=404, detail="Document not found. Upload a PDF first.")
        try:
            return answer_question(index, req.question, top_k=req.top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
