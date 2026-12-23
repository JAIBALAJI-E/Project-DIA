"""Add PDFs to the built-in library. Needs Ollama.

python ingest.py             add PDFs in the data folder that are not indexed yet
python ingest.py --rebuild   index every PDF again
"""
from __future__ import annotations

import sys
from pathlib import Path

import ollama
from pypdf import PdfReader

from assistant import DATA_PATH, Library
from models import EMBEDDING_MODEL, OLLAMA_ERRORS
from search import source_name, split_pages

BATCH = 64


def index_pdf(library: Library, path: Path) -> int:
    """Index one PDF. The old copy is removed only after the new one is fully saved."""
    chunks = split_pages((p.extract_text() or "" for p in PdfReader(path).pages), path.name)
    if not chunks:
        raise ValueError(f"No readable text in {path.name}. Scanned PDFs need OCR first.")
    stored = library.db.get(include=["metadatas"])
    old = [i for i, m in zip(stored["ids"], stored["metadatas"]) if source_name(m) == path.name]
    added: list[str] = []
    try:
        for start in range(0, len(chunks), BATCH):
            added += library.db.add_documents(chunks[start:start + BATCH])
    except Exception:
        if added:
            library.db.delete(ids=added)
        raise
    if old:
        library.db.delete(ids=old)
    library.refresh()
    return len(chunks)


def main() -> int:
    try:
        ollama.embed(model=EMBEDDING_MODEL, input="test")
    except OLLAMA_ERRORS as error:
        print(f"Cannot use the embedding model: {error}")
        print(f"Open Ollama, then run: ollama pull {EMBEDDING_MODEL}")
        return 1

    library = Library()
    indexed = library.files
    pdfs = sorted(p for p in DATA_PATH.iterdir() if p.suffix.lower() == ".pdf")
    todo = pdfs if "--rebuild" in sys.argv else [p for p in pdfs if p.name not in indexed]
    if not todo:
        print("All PDFs are already indexed.")
    failed = 0
    for path in todo:
        print(f"Indexing {path.name} ...", flush=True)
        try:
            print(f"  done, {index_pdf(library, path)} passages")
        except Exception as error:  # keep going with the other PDFs
            failed = 1
            print(f"  failed: {error}")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
