# chat-with-pdf

Upload a PDF, index its chunks, and ask questions with explicit `[Page N]` citations — works 100% offline or with Gemini / OpenAI-compatible providers.

## Features

- Extracts text per page using `pypdf` and splits into overlapping word chunks while keeping exact page numbers.
- Built-in **offline TF-IDF + cosine similarity** retrieval and sentence synthesis (`MODEL_PROVIDER=local`) — zero API keys required (uses exact word matching without stemming).
- Optional `gemini` or `openai` provider via `.env` with automatic offline fallback.
- FastAPI web UI (`--serve`) + direct CLI query mode (`--pdf ... --question ...`).
- Includes `examples/sample_handbook.pdf` so it runs out of the box.

![chat-with-pdf demo](docs/demo.svg)

## Install

```bash
cd projects/chat-with-pdf
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Query the sample PDF directly in the terminal:

```bash
chat-with-pdf --pdf examples/sample_handbook.pdf --question "What is the meal reimbursement limit?"
```

Sample output:

```text
Provider: local

Answer:
Meals during business travel are reimbursed up to INR 1200 per day with receipts. [Page 2] ...
```

Or launch the web UI:

```bash
chat-with-pdf --serve --port 8000
```

Open `http://127.0.0.1:8000` in your browser, upload a PDF, and ask questions. Matching words in citation excerpts are highlighted case-insensitively, using the offline retriever's ASCII word characters (letters, digits and underscores), without stemming. To enable an LLM, copy `.env.example` to `.env` and set `MODEL_PROVIDER=gemini` (or `openai`) with your API key.

## Running tests

```bash
pytest -q
```

The UI JavaScript tests also run when Node.js is installed; otherwise pytest skips them.

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and commit guidelines.

### Good first issues

1. Persist uploaded document indexes to disk (SQLite or JSON) so they survive server restarts.
2. Add semantic vector embeddings support via `sentence-transformers` or Gemini `text-embedding-004`.
3. Highlight matched query terms inside citation excerpts in the web UI.

## Roadmap

- [ ] Multi-PDF workspace chat across several uploaded documents
- [ ] Streaming SSE answers in FastAPI UI
- [ ] Export Q&A history as Markdown
