"""Step 1 of the RAG layer: load documents and split them into token-bounded chunks.

Lengths are measured with the model's own tokenizer (SmolLM2), because the budget that
matters is how many tokens of context fit into the prompt (training used MAX_LENGTH = 512).

Pipeline for one document:
    text -> paragraphs (headings glued to the next paragraph)
         -> (too long?) lines -> (a line too long?) sentences -> (still?) token windows  = units
    units -> packed greedily into chunks of <= max_tokens, each chunk starting with
             the last ~overlap tokens of the previous one

Try it from the project root:
    python -m rag.chunking README.md
"""
import re
from dataclasses import dataclass
from pathlib import Path

from dataset.chat_format import clean_text

DOC_SUFFIXES = (".md", ".txt")
PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")          # one or more blank lines
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")     # whitespace after . ! or ?
JOINER = "\n\n"                                   # how units are glued back together


@dataclass
class Chunk:
    chunk_id: str      # "<source>#<index>", unique across the corpus
    source: str        # path of the document, relative to the corpus folder
    text: str
    n_tokens: int      # measured on `text` exactly as stored


# ---------------------------------------------------------------- loading

def load_documents(folder) -> list[tuple[str, str]]:
    """All .md / .txt files under `folder` (recursively) as (relative_path, text) pairs.

    The relative path is used as the source name, so two README.md files in
    different subfolders do not get the same chunk ids.
    """
    root = Path(folder)
    documents = []
    for path in sorted(root.rglob("*")):            # sorted -> same chunk ids on every run
        if path.is_file() and path.suffix.lower() in DOC_SUFFIXES:
            text = clean_text(path.read_text(encoding="utf-8", errors="replace"))
            if text:
                documents.append((path.relative_to(root).as_posix(), text))
    return documents


# ---------------------------------------------------------------- token helpers

def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _n_tokens(tokenizer, text):
    return len(_encode(tokenizer, text))


def _token_windows(text, tokenizer, max_tokens):
    """Last resort for a single sentence longer than max_tokens: cut it by token ids.

    decode -> encode is not always an exact round trip, so a window is shrunk until
    its decoded text really fits.
    """
    ids = _encode(tokenizer, text)
    pieces, start = [], 0
    while start < len(ids):
        end = min(start + max_tokens, len(ids))
        piece = tokenizer.decode(ids[start:end])
        while end - start > 1 and _n_tokens(tokenizer, piece.strip()) > max_tokens:
            end -= 1
            piece = tokenizer.decode(ids[start:end])
        if piece.strip():
            pieces.append(piece.strip())
        start = end
    return pieces


def _is_heading(para):
    """A Markdown heading paragraph, e.g. '## Setup' (every line starts with '#')."""
    return all(line.lstrip().startswith("#") for line in para.splitlines())


def _paragraphs(text):
    """Paragraphs, with each heading glued to the paragraph that follows it,
    so '## Setup' ends up in the same chunk as the setup instructions."""
    paras, pending = [], ""
    for para in PARAGRAPH_SPLIT.split(text):
        para = para.strip()
        if not para:
            continue
        if _is_heading(para):
            pending = f"{pending}{JOINER}{para}" if pending else para
            continue
        if pending:
            para, pending = f"{pending}{JOINER}{para}", ""
        paras.append(para)
    if pending:                       # a heading at the very end of the document
        paras.append(pending)
    return paras


def _split_long_line(line, tokenizer, max_tokens):
    """A single line that is too long: sentences, then token windows."""
    pieces = []
    for sent in SENTENCE_SPLIT.split(line):
        sent = sent.strip()
        if not sent:
            continue
        if _n_tokens(tokenizer, sent) <= max_tokens:
            pieces.append(sent)
        else:
            pieces.extend(_token_windows(sent, tokenizer, max_tokens))
    return pieces


# A unit is (text, group, sep):
#   group - index of the paragraph it comes from
#   sep   - how it is glued to the previous unit of the SAME paragraph:
#           "\n" between lines, " " between sentences of one line.
# Units from different paragraphs are always glued with JOINER ("\n\n").

def _join(units):
    out = units[0][0]
    for prev, (text, group, sep) in zip(units, units[1:]):
        out += (sep if group == prev[1] else JOINER) + text
    return out


TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}")   # the |---|---| line under a table header


def _is_sticky(lines, i):
    """Lines that must not end a chunk: headings, a table header row and its |---| line.
    They are glued to the line that follows them."""
    line = lines[i].strip()
    nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
    return line.startswith("#") or bool(TABLE_SEPARATOR.match(line)) or bool(TABLE_SEPARATOR.match(nxt))


def _line_units(para, tokenizer, max_tokens):
    """(line, sep) pairs of an over-long paragraph. Sticky lines are merged into the next
    line (if the result still fits), and blank lines become a JOINER separator."""
    lines = para.split("\n")
    out, held, held_sep, sep = [], "", "\n", "\n"
    for i, line in enumerate(lines):
        if not line.strip():                          # blank line (after a glued heading)
            if held:
                held += "\n"
            else:
                sep = JOINER
            continue
        if held:
            merged = held + "\n" + line
            if _n_tokens(tokenizer, merged) <= max_tokens:
                line, this_sep = merged, held_sep
            else:                                     # does not fit: give up gluing
                out.append((held.strip(), held_sep))
                this_sep = "\n"
            held = ""
        else:
            this_sep = sep
        if _is_sticky(lines, i) and i + 1 < len(lines):
            held, held_sep = line, this_sep
        else:
            out.append((line, this_sep))
        sep = "\n"
    if held:
        out.append((held.strip(), held_sep))
    return out


def _split_into_units(text, tokenizer, max_tokens):
    """Paragraphs -> lines -> sentences -> token windows, each level used only when
    the previous one is too long.

    Guarantee: every returned unit fits into max_tokens on its own.
    """
    units = []
    for g, para in enumerate(_paragraphs(text)):
        if _n_tokens(tokenizer, para) <= max_tokens:
            units.append((para, g, JOINER))
            continue
        # too long: work line by line (tables, lists and code are line-structured);
        # a line that is itself too long is split into sentences / token windows
        pieces = []                                   # (text, sep) inside this paragraph
        for line, sep in _line_units(para, tokenizer, max_tokens):
            if _n_tokens(tokenizer, line) <= max_tokens:
                pieces.append((line, sep))
            else:
                for j, part in enumerate(_split_long_line(line, tokenizer, max_tokens)):
                    pieces.append((part, sep if j == 0 else " "))
        # every line / sentence becomes its own unit; chunk_text packs them and
        # glues units of the same paragraph with their own separator
        units.extend((piece.strip(), g, sep) for piece, sep in pieces if piece.strip())
    return units


def _overlap_tail(text, tokenizer, overlap):
    """About the last `overlap` tokens of `text`, cut at a clean boundary.

    Preferred: the last whole lines that fit into `overlap` tokens (whole table rows,
    list items, code lines). If even the last line is longer, it is still taken whole
    when it is at most 2 * overlap tokens. Only longer lines (usually prose) are cut:
    the last `overlap` tokens, starting at a word boundary.
    """
    if overlap <= 0:
        return ""
    if _n_tokens(tokenizer, text) <= overlap:
        return ""                 # the whole chunk would be repeated; not useful

    lines = text.split("\n")
    tail_lines = []
    for line in reversed(lines):
        if _n_tokens(tokenizer, "\n".join([line] + tail_lines)) > overlap:
            break
        tail_lines.insert(0, line)
    tail = "\n".join(tail_lines).strip()
    if tail:
        return tail
    last = lines[-1].strip()
    if last and _n_tokens(tokenizer, last) <= 2 * overlap:
        return last               # one long line (e.g. a table row): keep it whole

    # the last line alone is longer than `overlap`: cut by tokens
    tail = tokenizer.decode(_encode(tokenizer, text)[-overlap:])
    # SmolLM2 (byte-level BPE) puts the space at the start of a word token, so a tail
    # that does not start with whitespace begins in the middle of a word: drop that piece.
    if tail and not tail[0].isspace():
        parts = tail.split(maxsplit=1)
        tail = parts[1] if len(parts) == 2 else ""
    return tail.strip()


# ---------------------------------------------------------------- chunking

def chunk_text(text, source, tokenizer, max_tokens=128, overlap=32) -> list[Chunk]:
    if not 0 <= overlap < max_tokens:
        raise ValueError("need 0 <= overlap < max_tokens")

    units = _split_into_units(text, tokenizer, max_tokens)
    texts = []        # finished chunk texts
    current = []      # units of the chunk being built (maybe an overlap tail first)

    for unit in units:
        if not current or _n_tokens(tokenizer, _join(current + [unit])) <= max_tokens:
            current.append(unit)
            continue

        # `unit` does not fit: close the current chunk and start the next one
        closed = _join(current)
        texts.append(closed)
        tail = _overlap_tail(closed, tokenizer, overlap)
        # the tail belongs to the paragraph of the last unit, so a table continues with "\n"
        tail_unit = (tail, current[-1][1], JOINER)
        # tail + unit can be too long even though each fits alone -> then skip the overlap
        if tail and _n_tokens(tokenizer, _join([tail_unit, unit])) <= max_tokens:
            current = [tail_unit, unit]
        else:
            current = [unit]

    if current:
        texts.append(_join(current))

    # n_tokens is measured on the final text, not summed from the parts:
    # tokens can merge across the joins, so the sum would not be exact.
    return [Chunk(chunk_id=f"{source}#{i}", source=source, text=t,
                  n_tokens=_n_tokens(tokenizer, t))
            for i, t in enumerate(texts)]


def chunk_documents(docs, tokenizer, **kw) -> list[Chunk]:
    """docs: (source, text) pairs, e.g. from load_documents. kw goes to chunk_text."""
    chunks = []
    for source, text in docs:
        chunks.extend(chunk_text(text, source, tokenizer, **kw))
    return chunks


# ---------------------------------------------------------------- quick look

if __name__ == "__main__":
    import sys
    from srs.training.help_func import get_tokenizer   # heavy import, only when run directly

    # default: the README at the project root, whatever folder the script is started from
    project_root = Path(__file__).resolve().parent.parent
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else project_root / "README.md"
    tok = get_tokenizer()
    if target.is_dir():
        docs = load_documents(target)
    else:
        docs = [(target.name, clean_text(target.read_text(encoding="utf-8")))]
    chunks = chunk_documents(docs, tok, max_tokens=128, overlap=32)

    sizes = [c.n_tokens for c in chunks]
    print(f"{len(docs)} document(s) -> {len(chunks)} chunks, "
          f"tokens min/avg/max = {min(sizes)}/{sum(sizes) / len(sizes):.0f}/{max(sizes)}\n")
    for c in chunks[:5]:
        print(f"--- {c.chunk_id} ({c.n_tokens} tokens)\n{c.text}\n")
