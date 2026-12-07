"""CLI entry point for chat-with-pdf."""

import argparse
import os
from pathlib import Path
import sys
import uvicorn

from .rag import answer_question, build_index, extract_chunks_from_pdf
from .web import create_app


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        if k.strip() and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat-with-pdf",
        description="Query a PDF with page citations (CLI or FastAPI web UI).",
    )
    parser.add_argument("--serve", action="store_true", help="Launch the FastAPI web server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --serve (default: 8000).")
    parser.add_argument("--pdf", help="Path to a PDF file for direct CLI query.")
    parser.add_argument("--question", "-q", help="Question to ask about --pdf.")
    parser.add_argument("--provider", choices=["local", "gemini", "openai"], help="Override MODEL_PROVIDER.")
    return parser


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(Path.cwd() / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.serve:
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port)
        return 0

    if not args.pdf or not args.question:
        parser.error("Provide --serve OR both --pdf and --question.")

    pdf_path = Path(args.pdf)
    if not pdf_path.is_file():
        print(f"Error: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    pages, chunks = extract_chunks_from_pdf(pdf_path)
    index = build_index(pages, chunks)
    result = answer_question(index, args.question, provider=args.provider)

    print(f"Provider: {result['provider']}")
    if "warning" in result:
        print(f"Warning: {result['warning']}", file=sys.stderr)
    print(f"\nAnswer:\n{result['answer']}\n")
    print("Citations:")
    for cite in result["citations"]:
        print(f"  - Page {cite['page']} (score {cite['score']}): {cite['excerpt'][:100]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
