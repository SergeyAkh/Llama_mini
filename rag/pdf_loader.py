"""Turn PDF files into documents for the RAG layer.

One document per page: (source, text) with source = "<file name>#p<page number>",
the same shape as rag.wiki_corpus.load_wiki_documents, so the pages go straight
into rag.chunking.chunk_documents and the chunk ids show the page.

PDF text needs cleaning before chunking: lines are wrapped, words are hyphenated
at line ends, headers/footers repeat on every page.

Try it from the project root:
    python -m rag.pdf_loader path/to/file.pdf
"""
import logging
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import pypdf

from dataset.chat_format import clean_text

MIN_CHARS_PER_PAGE = 20       # below this on average -> probably a scanned PDF (no text layer)
HEADER_FOOTER_SHARE = 0.5     # a first/last line seen on at least this share of pages is dropped
SHORT_LINE_RATIO = 0.7        # a line shorter than this x typical length ends a paragraph

DIGITS = re.compile(r"\d+")
HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")      # "retrie-\nval" -> "retrieval"
SENTENCE_END = (".", "?", "!", ":")
BULLET = re.compile(r"^\s*([•▪◦‣\-–*]|\d+[.)])\s")


class NoTextLayerError(ValueError):
    """The PDF has (almost) no extractable text, e.g. a scanned document that needs OCR."""


# ---------------------------------------------------------------- extraction

def _extract_pages(path) -> list[str]:
    """Raw text of every page, in order (empty string for a page without text)."""
    reader = pypdf.PdfReader(path)
    return [page.extract_text() or "" for page in reader.pages]


def _normalize(text) -> str:
    """Ligatures (ﬁ -> fi), soft hyphens, non-breaking spaces."""
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\u00ad", "")


def _join_hyphenated(text) -> str:
    """Words split at a line end: 'retrie-\\nval' -> 'retrieval'."""
    return HYPHEN_BREAK.sub(r"\1\2", text)

def _edge_key(line: str) -> str:
    return DIGITS.sub("", line).strip()

def _repeated_edge_lines(pages) -> set[str]:
    """First and last lines that appear on many pages (running title, page numbers).

    Compare lines with digits removed, so 'Page 3' and 'Page 4' count as the same line.
    """
    if len(pages) < 3:
        return set()

    counts = Counter()
    for page in pages:
        lines = [ln for ln in page.splitlines() if ln.strip()]
        if not lines:
            continue
        edges = {_edge_key(lines[0]), _edge_key(lines[-1])}
        counts.update(edges)

    threshold = HEADER_FOOTER_SHARE * len(pages)
    return {key for key, n in counts.items() if n >= threshold}


def _drop_edge_lines(text, repeated) -> str:
    """Remove the repeated header/footer lines from the start and end of one page."""
    if not repeated:
        return text
    lines = text.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    if not idx:
        return text

    drop = set()
    for i in (idx[0], idx[-1]):
        if _edge_key(lines[i]) in repeated:
            drop.add(i)

    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def _lines_to_paragraphs(text) -> str:
    """Join wrapped lines back into paragraphs, paragraphs separated by a blank line.

    A line ends a paragraph if it ends a sentence and the next line starts with a capital,
    or if it is clearly shorter than the typical line on this page.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    lengths = [len(ln) for ln in lines if ln]
    if not lengths:
        return ""
    typical = statistics.median(lengths)
    paragraphs, current = [], []
    def close():
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for i, line in enumerate(lines):
        if not line:              # an existing blank line is already a break
            close()
            continue

        current.append(line)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""

        ends_sentence = line.endswith(SENTENCE_END) and nxt[:1].isupper()
        is_short = len(line) < SHORT_LINE_RATIO * typical

        next_is_bullet = bool(BULLET.match(nxt))
        if ends_sentence or is_short or next_is_bullet:
            close()

    close()                       # whatever is left after the last line
    return "\n\n".join(paragraphs)


def clean_page(text, repeated=frozenset()) -> str:
    """All cleaning steps for one page, in order."""
    text = _normalize(text)
    text = _drop_edge_lines(text, repeated)
    text = _join_hyphenated(text)
    text = _lines_to_paragraphs(text)
    return clean_text(text)


class NoTextLayerError(ValueError):
    """The PDF has (almost) no extractable text, e.g. a scanned document that needs OCR."""

def load_pdf(path) -> list[tuple[str, str]]:
    """One (source, text) pair per page that has text after cleaning.

    Raises NoTextLayerError if the PDF has (almost) no text.
    """
    path = Path(path)
    pages = _extract_pages(path)
    total_chars = sum(len("".join(p.split())) for p in pages)
    if not pages or total_chars / len(pages) < MIN_CHARS_PER_PAGE:
        raise NoTextLayerError(
            f"{path.name}: ~{total_chars // max(len(pages), 1)} chars/page; "
            "probably scanned, needs OCR"
        )

    pages = [_normalize(p) for p in pages]
    repeated = _repeated_edge_lines(pages)

    result = []
    for i, page in enumerate(pages, start=1):
        text = _drop_edge_lines(page, repeated)
        text = _join_hyphenated(text)
        text = _lines_to_paragraphs(text)
        if text.strip():
            result.append((f"{path.name} p.{i}", text))
    return result

log = logging.getLogger(__name__)

def load_pdfs(paths) -> list[tuple[str, str]]:
    """Several PDFs into one list of documents."""
    docs = []
    for path in paths:
        try:
            docs.extend(load_pdf(path))
        except NoTextLayerError as e:
            log.warning("skipping %s", e)
    return docs


# ---------------------------------------------------------------- quick look

if __name__ == "__main__":
    import sys
    from srs.training.help_func import get_tokenizer
    from rag.chunking import chunk_documents

    docs = load_pdf(sys.argv[1])
    chunks = chunk_documents(docs, get_tokenizer(), max_tokens=128, overlap=32)

    sizes = [c.n_tokens for c in chunks]
    print(f"{len(docs)} pages -> {len(chunks)} chunks, "
          f"tokens min/avg/max = {min(sizes)}/{sum(sizes) / len(sizes):.0f}/{max(sizes)}\n")
    for c in chunks[:3]:
        print(f"--- {c.chunk_id} ({c.n_tokens} tokens)\n{c.text}\n")