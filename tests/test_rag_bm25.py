"""Tests for rag/bm25.py (step 2). Run from the project root:
    python3 tests/test_rag_bm25.py

Expected interface:
    tokenize(text) -> list[str]
    BM25Index(chunks, k1=1.5, b=0.75)
    BM25Index.search(query, k=5) -> list[tuple[Chunk, float]]   best first, only scores > 0
"""
import math
import sys
from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import Chunk
from rag.bm25 import tokenize, BM25Index


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        check.failed += 1
check.failed = 0


def make(texts):
    return [Chunk(chunk_id=f"doc#{i}", source="doc", text=t, n_tokens=0) for i, t in enumerate(texts)]


def ids(results):
    return [c.chunk_id for c, _ in results]


# 1. tokenize: lowercase words and numbers, punctuation dropped, stop words dropped
toks = tokenize("The Capital of FRANCE is Paris, since 987!")
check(toks == ["capital", "france", "paris", "since", "987"], f"tokenize: {toks}")
check(tokenize("") == [] and tokenize("the of and") == [], "tokenize: empty / only stop words -> []")

corpus = make([
    "Paris is the capital and largest city of France.",                      # 0
    "Berlin is the capital of Germany.",                                     # 1
    "The Eiffel Tower is a wrought-iron tower in Paris.",                    # 2
    "Lincoln was the 16th president of the United States.",                  # 3
    "Kangaroos are marsupials that live in Australia.",                      # 4
    "Germany Germany Germany " + "and many other words about Europe " * 10,  # 5 long, repeats a word
])
index = BM25Index(corpus)

# 2. basic ranking
res = index.search("capital of France", k=3)
check(ids(res)[:1] == ["doc#0"], f"'capital of France' -> doc#0 first, got {ids(res)}")
check(all(isinstance(c, Chunk) and isinstance(s, float) for c, s in res), "results are (Chunk, float) pairs")
check([s for _, s in res] == sorted((s for _, s in res), reverse=True), "scores are sorted, best first")
check(len(index.search("capital", k=1)) == 1, "k limits the number of results")

# 3. idf: a rare word counts more than a common one
res = index.search("president capital", k=6)
check(ids(res)[0] == "doc#3", f"rare word 'president' (1 doc) beats common 'capital' (2 docs), got {ids(res)}")

# 4. only matching chunks are returned
check(set(ids(index.search("kangaroos", k=10))) == {"doc#4"}, "chunks without a query word are not returned")
check(index.search("quantum chromodynamics") == [], "no matching word -> []")
check(index.search("") == [] and index.search("the of") == [], "empty / stop-word query -> []")

# 5. length normalisation (b) and term-frequency saturation (k1)
res = dict((c.chunk_id, s) for c, s in index.search("Germany", k=10))
check(res["doc#1"] > 0 and res["doc#5"] > 0, "both chunks with 'Germany' are found")
check(res["doc#5"] < 3 * res["doc#1"], "3x the word in a long chunk does not give 3x the score (k1 saturation + b)")
no_b = dict((c.chunk_id, s) for c, s in BM25Index(corpus, b=0.0).search("Germany", k=10))
check(no_b["doc#5"] > res["doc#5"], "b=0 (no length normalisation) scores the long chunk higher than b=0.75")

# 6. exact score of one case, with the formula from the spec
#    idf(t)  = ln((N - df + 0.5) / (df + 0.5) + 1)
#    score   = sum over query words of  idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avgdl))
small = make(["apple banana", "apple cherry cherry", "date"])
lens = [2, 3, 1]
avgdl = sum(lens) / 3
k1, b = 1.5, 0.75
idf = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1)              # 'cherry' is in 1 of 3 chunks
tf = 2
expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[1] / avgdl))
got = BM25Index(small).search("cherry", k=1)
check(got and abs(got[0][1] - expected) < 1e-9, f"BM25 score matches the formula ({got[0][1] if got else None} vs {expected:.6f})")

# 7. a repeated query word counts once per occurrence in the query
one = BM25Index(small).search("cherry", k=1)[0][1]
two = BM25Index(small).search("cherry cherry", k=1)[0][1]
check(abs(two - 2 * one) < 1e-9, "repeating a word in the query doubles its contribution")

print("\n%s" % ("ALL TESTS PASSED" if check.failed == 0 else "%d TEST(S) FAILED" % check.failed))
sys.exit(1 if check.failed else 0)
