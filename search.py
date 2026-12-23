"""Word search (BM25) shared by the PDF library and the PDFs attached to a chat."""
from __future__ import annotations

import math
import ntpath
import re
from collections import Counter
from typing import Any, Iterable, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

STOPWORDS = set(
    """a about after all also am an and any are as at be because been before being but by can could
    did do does doing for from get give go good had has have having hello help her hey hi him his
    how i if in into is it its just know like make many me more most much my need no not of okay on
    one or other our out please should so some someone tell than thank thanks that the their them
    then there these they this those to too up us use very want was we were what when where which
    who why will with would you your explain describe mean means kind cause symptom sign treat
    treatment treated prevent prevention health medical disease patient person people spread
    transmitted transmission infection infected yesterday today day week month year since last
    period curable cure cured signs type first long serious child children old""".split()
)
# Hepatitis A and B spread differently, so the letter has to count as part of the name.
HEPATITIS = re.compile(r"\b(?:hepatitis|hep)[\s-]+([a-e])\b|\bh([a-e])v\b|\bh(b)sag\b", re.I)


def words(text: str) -> list[str]:
    text = HEPATITIS.sub(lambda m: f"hepatitis hepatitis{(m[1] or m[2] or m[3]).lower()}", text)
    text = re.sub(r"\btb\b", "tuberculosis", text, flags=re.I)
    result = []
    for word in re.findall(r"[^\W_]+", text.lower()):
        if len(word) > 5:  # British and American spelling: diarrhoea/diarrhea, anaemia/anemia
            word = word.replace("oe", "e").replace("ae", "e")
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "is", "us")):
            word = word[:-1]
        if len(word) > 1 and word not in STOPWORDS:
            result.append(word)
    return result


def split_pages(pages: Iterable[str], source: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    documents = [
        Document(page_content=text, metadata={"source": source, "page": number})
        for number, text in enumerate(pages)
    ]
    return [d for d in splitter.split_documents(documents) if d.page_content.strip()]


def source_name(metadata: dict[str, Any]) -> str:
    # ntpath understands both "data\\book.pdf" and "data/book.pdf"
    return ntpath.basename(str(metadata.get("source", "Reference document")))


def source_label(metadata: dict[str, Any]) -> str:
    page = metadata.get("page")
    name = source_name(metadata)
    return f"{name}, page {page + 1}" if isinstance(page, int) else name


def page_key(document: Document) -> tuple:
    return source_name(document.metadata), document.metadata.get("page")


class WordIndex:
    def __init__(self, documents: Sequence[Document]) -> None:
        self.documents = list(documents)
        self.counts = [Counter(words(d.page_content)) for d in self.documents]
        self.frequency = Counter(word for counts in self.counts for word in counts)
        self.pages: dict[tuple, Counter] = {}
        for document, counts in zip(self.documents, self.counts):
            self.pages.setdefault(page_key(document), Counter()).update(counts)
        self._average = sum(sum(c.values()) for c in self.counts) / max(1, len(self.counts))

    def idf(self, word: str) -> float:
        n = self.frequency[word]
        return math.log(1 + (len(self.documents) - n + 0.5) / (n + 0.5))

    def key_word(self, query: Sequence[str]) -> str:
        """The rarest word is usually the topic: 'dengue' in 'is dengue fever serious'."""
        return min(query, key=lambda w: self.frequency[w])

    def rank(self, query: Sequence[str]) -> list[tuple[float, Document, Counter]]:
        """Best matches first. Repeating a word in the query gives it more weight."""
        weights = Counter(query)
        ranked = []
        for document, counts in zip(self.documents, self.counts):
            length = sum(counts.values()) / (self._average or 1)
            score = sum(
                weight * self.idf(word) * counts[word] * 2.2
                / (counts[word] + 1.2 * (0.25 + 0.75 * length))
                for word, weight in weights.items()
                if counts[word]
            )
            if score:
                ranked.append((score, document, counts))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked
