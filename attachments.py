"""PDFs attached to one chat. They stay in memory and are never written to disk."""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass

from langchain_core.documents import Document
from pypdf import PdfReader

from search import WordIndex, split_pages

# pypdf prints pages of font warnings that do not matter here.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)

MAX_FILES = 10
MAX_PAGES = 300
MAX_MB = 25

OVERVIEW = re.compile(
    r"\bsummar|\boverview\b|\bmain (points|ideas?)\b|\bkey (points|findings|takeaways)\b"
    r"|\b(explain|describe|analy[sz]e|read|review|check|what('s| is| are|s)?)\b.{0,25}"
    r"\b(pdfs?|documents?|files?|reports?|attachments?)\b",
    re.I,
)


class AttachmentError(ValueError):
    """The PDF cannot be used; the message is shown to the user."""


@dataclass
class Attachment:
    name: str
    pages: list[str]
    unreadable: int  # pages with no text, usually scans

    def __post_init__(self) -> None:
        self.chunks = split_pages(self.pages, self.name)


def read_attachment(name: str, data: bytes) -> Attachment:
    if len(data) > MAX_MB * 1024 * 1024:
        raise AttachmentError(f"{name} is larger than {MAX_MB} MB.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise AttachmentError(f"{name} is password protected. Remove the password first.")
        count = len(reader.pages)
        if count > MAX_PAGES:
            raise AttachmentError(f"{name} has {count} pages. The limit is {MAX_PAGES}.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except AttachmentError:
        raise
    except Exception as error:  # damaged PDFs fail in many different ways
        raise AttachmentError(f"{name} could not be read. The file may be damaged.") from error
    empty = sum(len(text.strip()) < 15 for text in pages)
    if empty == len(pages):
        raise AttachmentError(
            f"{name} has no readable text. It looks like a scan or photo, which this app "
            "cannot read yet."
        )
    return Attachment(name, pages, empty)


def _fit(documents: list[Document], budget: int) -> list[Document]:
    chosen, used = [], 0
    for document in documents:
        if used + len(document.page_content) > budget:
            break
        chosen.append(document)
        used += len(document.page_content)
    return chosen


def _in_order(documents: list[Document], attachments: list[Attachment]) -> list[Document]:
    order = {id(c): n for n, c in enumerate(c for a in attachments for c in a.chunks)}
    return sorted(documents, key=lambda d: order[id(d)])


def fits_whole(attachments: list[Attachment], budget: int) -> bool:
    return sum(len(p) for a in attachments for p in a.pages) <= budget


def is_overview(question: str) -> bool:
    return bool(OVERVIEW.search(question))


def select(
    attachments: list[Attachment], question: str, query: list[str], budget: int
) -> tuple[list[Document], str]:
    """Pick the text to give the model. Returns it with how it was picked."""
    if fits_whole(attachments, budget):
        return [
            Document(page_content=text.strip(), metadata={"source": a.name, "page": number})
            for a in attachments for number, text in enumerate(a.pages) if text.strip()
        ], "all"

    ranked = [d for _, d, _ in WordIndex([c for a in attachments for c in a.chunks]).rank(query)]
    if ranked and not is_overview(question):
        return _in_order(_fit(ranked, budget), attachments), "search"

    # Overview: the start of each file, then passages spread evenly through it.
    chosen, share = [], budget // len(attachments)
    for attachment in attachments:
        count = min(len(attachment.chunks), max(1, share // 800))
        step = len(attachment.chunks) / count
        chosen += _fit([attachment.chunks[int(n * step)] for n in range(count)], max(share, 800))
    return _fit(chosen, budget), "sample"
