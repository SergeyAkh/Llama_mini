"""Tests for rag/chunking.py. Run from the project root:
    python3 tests/test_rag_chunking.py

Uses the real SmolLM2 tokenizer from srs/tokenizer when transformers is installed,
otherwise a simple whitespace tokenizer (enough to test the packing logic).
"""
import re
import sys
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunking import Chunk, load_documents, chunk_text, chunk_documents, JOINER


class FakeTokenizer:
    """One token per word; the leading whitespace belongs to the word, like byte-level BPE."""
    def __init__(self):
        self.vocab, self.inv = {}, {}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in re.findall(r"\s*\S+|\s+", text):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab)
                self.inv[self.vocab[piece]] = piece
            ids.append(self.vocab[piece])
        return ids

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        from srs.LLM.config import Config
        return AutoTokenizer.from_pretrained(Config.TOKENIZER_PATH), "SmolLM2 tokenizer"
    except Exception as e:                       # no transformers / no saved tokenizer
        return FakeTokenizer(), f"fake whitespace tokenizer ({type(e).__name__})"


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        check.failed += 1
check.failed = 0


def words(text):
    return re.findall(r"\w+", text)


tok, tok_name = load_tokenizer()
print(f"using {tok_name}\n")
MAX, OVERLAP = 128, 32
readme = (ROOT / "README.md").read_text(encoding="utf-8")

# 1. basic guarantees on a real document
chunks = chunk_text(readme, "README.md", tok, max_tokens=MAX, overlap=OVERLAP)
check(len(chunks) > 1, f"README is split into several chunks ({len(chunks)})")
check(all(isinstance(c, Chunk) for c in chunks), "chunk_text returns Chunk objects")
check(all(c.n_tokens <= MAX for c in chunks), f"every chunk fits (max {max(c.n_tokens for c in chunks)} <= {MAX})")
check(all(c.text.strip() for c in chunks), "no empty chunks")
check(all(c.n_tokens == len(tok.encode(c.text, add_special_tokens=False)) for c in chunks),
      "n_tokens matches the stored text exactly")
check(len({c.chunk_id for c in chunks}) == len(chunks), "chunk ids are unique")

# 2. nothing is lost
covered = set(w for c in chunks for w in words(c.text))
missing = [w for w in words(readme) if w not in covered]
check(not missing, f"every word of the README is in some chunk (missing: {missing[:5]})")

# 3. overlap: many short paragraphs -> each chunk starts with the end of the previous one
paras = [f"Paragraph {i} talks about topic number {i} in a few plain words." for i in range(60)]
text = JOINER.join(paras)
small = chunk_text(text, "paras", tok, max_tokens=64, overlap=16)
shared = sum(1 for a, b in zip(small, small[1:]) if b.text.split(JOINER)[0] in a.text)
check(len(small) > 2 and shared == len(small) - 1,
      f"neighbouring chunks share text ({shared}/{len(small) - 1} pairs)")
no_ovl = chunk_text(text, "paras", tok, max_tokens=64, overlap=0)
check(sum(len(words(c.text)) for c in no_ovl) == len(words(text)), "overlap=0 -> no text repeated")

# 4. one paragraph longer than max_tokens is split by sentences
long_para = " ".join(f"Sentence {i} is here to make this paragraph long." for i in range(80))
parts = chunk_text(long_para, "long", tok, max_tokens=MAX, overlap=OVERLAP)
check(len(parts) > 1 and all(c.n_tokens <= MAX for c in parts), f"long paragraph is split ({len(parts)} chunks, all fit)")
check(all(c.text.endswith("paragraph long.") for c in parts),
      "sentence split: every chunk ends at the end of a sentence")
check(not any(JOINER in c.text for c in parts), "sentences of one paragraph are joined with a space, not a blank line")

# 5. one sentence without any punctuation longer than max_tokens -> token windows
run_on = " ".join(f"word{i}" for i in range(600))
win = chunk_text(run_on, "run_on", tok, max_tokens=MAX, overlap=OVERLAP)
check(len(win) > 1 and all(c.n_tokens <= MAX for c in win), f"run-on sentence is cut into token windows ({len(win)} chunks)")
check(set(words(run_on)) <= set(w for c in win for w in words(c.text)), "token windows lose no words")

# 5b. a long Markdown table is split between rows, never inside a row
rows = ["| Path | Contents |", "|---|---|"] + [f"| `dir{i}/file{i}.py` | does task number {i} for the project |" for i in range(40)]
table = "\n".join(rows)
tab = chunk_text(table, "table", tok, max_tokens=MAX, overlap=OVERLAP)
new_parts = [c.text.split(JOINER)[-1] for c in tab]     # the part of each chunk that is not overlap
check(len(tab) > 1 and all(line in rows for p in new_parts for line in p.split("\n")),
      f"long table is cut between rows ({len(tab)} chunks, every new line is a whole row)")
check(all(c.text.split("\n")[0] in rows for c in tab), "overlap starts at a whole table row")
check(not any(JOINER in c.text for c in tab), "no blank line inside a split table")

# 5b2. heading + table header never end a chunk; rows longer than the overlap are kept whole
intro = "Intro words " * 28                                   # fills most of the first chunk
long_rows = [f"| `pkg{i}/module_{i}.py`, `pkg{i}/helper_{i}.py` | handles step {i} of the pipeline with extra words here |" for i in range(12)]
md = JOINER.join([intro.strip(), "## What is in here", "| Path | Contents |\n|---|---|\n" + "\n".join(long_rows)])
mc = chunk_text(md, "md", tok, max_tokens=80, overlap=10)        # each row is longer than overlap=10
def last_line(c): return c.text.strip().split("\n")[-1].strip()
check(not any(last_line(c).startswith("#") or last_line(c) in ("| Path | Contents |", "|---|---|") for c in mc),
      "no chunk ends with a heading, table header or |---| line")
check(any("## What is in here" in c.text and long_rows[0] in c.text for c in mc),
      "heading, table header and first row are in the same chunk")
row_chunks = [c for c in mc if c.text.startswith("|") or c.text.startswith("`")]
check(all(c.text.split("\n")[0] in long_rows for c in row_chunks[1:]) and len(row_chunks) > 1,
      "overlap keeps a whole row even when the row is longer than `overlap`")

# 5c. a heading stays in the same chunk as the paragraph under it
doc = JOINER.join(["# Title", "Intro " * 60, "## Setup", "Run pip install -r requirements.txt first."])
hd = chunk_text(doc, "hd", tok, max_tokens=64, overlap=0)
check(any("## Setup" in c.text and "pip install" in c.text for c in hd), "heading is kept with its paragraph")
check(not any(c.text.strip().endswith("## Setup") for c in hd), "no chunk ends with a dangling heading")

# 6. edge cases
check(chunk_text("", "empty", tok) == [], "empty text -> no chunks")
one = chunk_text("Just one short line.", "one", tok)
check(len(one) == 1 and one[0].chunk_id == "one#0", "short text -> exactly one chunk")
try:
    chunk_text(readme, "x", tok, max_tokens=32, overlap=32)
    check(False, "overlap >= max_tokens raises ValueError")
except ValueError:
    check(True, "overlap >= max_tokens raises ValueError")

# 7. load_documents: recursive, relative names, only .md / .txt
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "sub").mkdir()
    (Path(d) / "a.md").write_text("Alpha doc.", encoding="utf-8")
    (Path(d) / "sub" / "a.md").write_text("Nested doc.\r\nSecond line.", encoding="utf-8")
    (Path(d) / "sub" / "b.txt").write_text("Beta doc.", encoding="utf-8")
    (Path(d) / "code.py").write_text("print('no')", encoding="utf-8")
    (Path(d) / "blank.txt").write_text("   \n", encoding="utf-8")
    docs = load_documents(d)
    names = [s for s, _ in docs]
    check(names == ["a.md", "sub/a.md", "sub/b.txt"], f"finds .md/.txt recursively with relative names {names}")
    check("\r" not in dict(docs)["sub/a.md"], "line endings are normalised")
    all_chunks = chunk_documents(docs, tok)
    check([c.chunk_id for c in all_chunks] == ["a.md#0", "sub/a.md#0", "sub/b.txt#0"],
          "chunk_documents: same file name in two folders -> different ids")

print("\n%s" % ("ALL TESTS PASSED" if check.failed == 0 else "%d TEST(S) FAILED" % check.failed))
sys.exit(1 if check.failed else 0)
