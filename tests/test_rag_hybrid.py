"""Tests for rag/hybrid.py (step 4). Run from the project root:
    python3 tests/test_rag_hybrid.py

Expected interface:
    HybridIndex(retrievers, k_rrf=60, depth=50)
        retrievers: list of objects with search(query, k) -> [(Chunk, score), ...]
        .search(query, k=5) -> list[tuple[Chunk, float]]   best first, score = RRF score

Reciprocal rank fusion (RRF): every retriever returns its top `depth` chunks; a chunk at
rank r (1 = best) in one list gets 1 / (k_rrf + r) from that list. A chunk's fused score is
the sum over all lists it appears in. The raw scores of the retrievers are NOT used, only
the ranks, so BM25 scores (0..20+) and cosine similarities (-1..1) can be combined.
"""
import sys
from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import Chunk
from rag.hybrid import HybridIndex


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        check.failed += 1
check.failed = 0


C = {name: Chunk(chunk_id=name, source="doc", text=f"text of {name}", n_tokens=0) for name in "ABCDEFG"}


class FixedRetriever:
    """Returns a fixed ranking for every query and remembers the k it was asked for."""
    def __init__(self, names, scores=None):
        self.names = names
        self.scores = scores or [float(len(names) - i) for i in range(len(names))]
        self.last_k = None

    def search(self, query, k=5):
        self.last_k = k
        return [(C[n], s) for n, s in zip(self.names, self.scores)][:k]


def ids(results):
    return [c.chunk_id for c, _ in results]


# 1. a chunk found by both retrievers beats chunks found by only one
bm25 = FixedRetriever(["A", "B", "C"])
dense = FixedRetriever(["D", "C", "E"])
res = HybridIndex([bm25, dense]).search("q", k=5)
check(ids(res)[0] == "C", f"chunk in both lists ranks first: {ids(res)}")
check(set(ids(res)) == set("ABCDE"), f"union of both lists, each chunk once: {ids(res)}")
check(len(ids(res)) == len(set(ids(res))), "no duplicates")

# 2. exact RRF scores
scores = dict((c.chunk_id, s) for c, s in res)
check(abs(scores["C"] - (1 / 63 + 1 / 62)) < 1e-12, f"C = 1/(60+3) + 1/(60+2) = {scores['C']:.6f}")
check(abs(scores["A"] - 1 / 61) < 1e-12, f"A = 1/(60+1) = {scores['A']:.6f}")
check(all(isinstance(c, Chunk) and isinstance(s, float) for c, s in res), "results are (Chunk, float) pairs")
check([s for _, s in res] == sorted((s for _, s in res), reverse=True), "sorted, best first")

# 3. raw scores do not matter, only ranks
loud = FixedRetriever(["A", "B", "C"], scores=[1000.0, 999.0, 998.0])     # huge BM25-like scores
quiet = FixedRetriever(["D", "C", "E"], scores=[0.31, 0.30, 0.29])         # small cosine scores
check(ids(HybridIndex([loud, quiet]).search("q", k=5)) == ids(res),
      "same ranks, very different raw scores -> same fused ranking")

# 4. ties are broken by order of first appearance (A before D: both rank 1, bm25 is listed first)
check(ids(res)[1:3] == ["A", "D"], f"tie at equal RRF score keeps retriever order: {ids(res)[1:3]}")

# 5. k and depth
check(len(HybridIndex([bm25, dense]).search("q", k=2)) == 2, "k limits the number of results")
h = HybridIndex([bm25, dense], depth=7)
h.search("q", k=2)
check(bm25.last_k == 7 and dense.last_k == 7, "each retriever is asked for `depth` results, not k")

# 6. k_rrf changes how much the top ranks dominate
steep = dict((c.chunk_id, s) for c, s in HybridIndex([bm25, dense], k_rrf=1).search("q", k=5))
check(abs(steep["A"] - 1 / 2) < 1e-12 and abs(steep["C"] - (1 / 4 + 1 / 3)) < 1e-12, "k_rrf is used in 1/(k_rrf + rank)")

# 7. one retriever only -> same order as that retriever
check(ids(HybridIndex([dense]).search("q", k=3)) == ["D", "C", "E"], "a single retriever keeps its own order")

# 8. empty results
empty = FixedRetriever([])
check(HybridIndex([empty, empty]).search("q") == [], "no results anywhere -> []")
check(ids(HybridIndex([empty, bm25]).search("q", k=3)) == ["A", "B", "C"], "one empty retriever is ignored")

print("\n%s" % ("ALL TESTS PASSED" if check.failed == 0 else "%d TEST(S) FAILED" % check.failed))
sys.exit(1 if check.failed else 0)
