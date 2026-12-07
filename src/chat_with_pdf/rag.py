"""PDF chunking, pure-Python TF-IDF retrieval, and configurable answer synthesis."""

from collections import Counter
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from pypdf import PdfReader

_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "your", "our", "all",
    "into", "about", "what", "when", "where", "which", "who", "how", "why",
    "is", "in", "on", "at", "to", "of", "by", "an", "as", "it", "or", "be",
}


@dataclass
class Chunk:
    page: int
    text: str


@dataclass
class PdfIndex:
    pages: int
    chunks: list[Chunk]
    idf: dict[str, float]
    vectors: list[dict[str, float]]


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]


def extract_chunks_from_pdf(
    source: Path | bytes,
    chunk_size: int = 120,
    overlap: int = 25,
) -> tuple[int, list[Chunk]]:
    """Extract word-windowed chunks from a PDF while preserving 1-based page numbers."""
    reader = PdfReader(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source))
    chunks: list[Chunk] = []
    step = max(10, chunk_size - overlap)

    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        words = text.split()
        if len(words) <= chunk_size:
            chunks.append(Chunk(page=page_idx, text=" ".join(words)))
            continue
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            chunks.append(Chunk(page=page_idx, text=" ".join(window)))
            if start + chunk_size >= len(words):
                break

    if not chunks:
        raise ValueError("PDF contains no extractable text.")
    return len(reader.pages), chunks


def _tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(tokens)
    total = len(tokens) or 1
    vec = {term: (cnt / total) * idf.get(term, 1.0) for term, cnt in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: v / norm for t, v in vec.items()}


def build_index(pages: int, chunks: list[Chunk]) -> PdfIndex:
    """Compute TF-IDF index over extracted PDF chunks."""
    tokenized = [_tokenize(c.text) for c in chunks]
    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))
    n = len(chunks) or 1
    idf = {term: math.log((1 + n) / (1 + freq)) + 1.0 for term, freq in df.items()}
    vectors = [_tfidf_vector(toks, idf) for toks in tokenized]
    return PdfIndex(pages=pages, chunks=chunks, idf=idf, vectors=vectors)


def retrieve(index: PdfIndex, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
    """Return top_k chunks ranked by cosine similarity."""
    q_tokens = _tokenize(question)
    if not q_tokens:
        return [(c, 0.0) for c in index.chunks[:top_k]]
    q_vec = _tfidf_vector(q_tokens, index.idf)
    scored: list[tuple[Chunk, float]] = []
    for chunk, vec in zip(index.chunks, index.vectors):
        score = sum(q_vec[t] * vec.get(t, 0.0) for t in q_vec)
        scored.append((chunk, round(score, 4)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def _local_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
    q_terms = set(_tokenize(question))
    parts: list[str] = []
    for chunk, _ in hits:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        best = max(
            sentences,
            key=lambda s: sum(1 for t in _tokenize(s) if t in q_terms),
            default=chunk.text[:220],
        )
        parts.append(f"{best.strip()} [Page {chunk.page}]")
    return " ".join(parts)


def _call_gemini(prompt: str, opener) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with opener(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai(prompt: str, opener) -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with opener(req, timeout=20) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


def answer_question(
    index: PdfIndex,
    question: str,
    provider: str | None = None,
    top_k: int = 3,
    opener=urllib.request.urlopen,
) -> dict:
    """Retrieve matching chunks and generate an answer with explicit page citations."""
    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    hits = retrieve(index, clean_q, top_k=top_k)
    chosen = (provider or os.environ.get("MODEL_PROVIDER", "local")).strip().lower()
    citations = [
        {"page": chunk.page, "score": score, "excerpt": chunk.text[:240]}
        for chunk, score in hits
    ]

    if chosen in ("gemini", "openai"):
        context = "\n\n".join(f"[Page {c.page}] {c.text}" for c, _ in hits)
        prompt = (
            "Answer the question strictly from the PDF excerpts below. "
            "Cite page numbers inline as [Page N].\n\n"
            f"Excerpts:\n{context}\n\nQuestion: {clean_q}"
        )
        try:
            text = _call_gemini(prompt, opener) if chosen == "gemini" else _call_openai(prompt, opener)
            return {"answer": text, "provider": chosen, "citations": citations}
        except (RuntimeError, urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError) as exc:
            fallback = _local_answer(clean_q, hits)
            return {
                "answer": fallback,
                "provider": "local (fallback)",
                "warning": f"{chosen} unavailable ({type(exc).__name__}); used offline answer.",
                "citations": citations,
            }

    return {"answer": _local_answer(clean_q, hits), "provider": "local", "citations": citations}
