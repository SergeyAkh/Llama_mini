"""Tests for rag/dense.py (step 3). Run from the project root:
    python3 tests/test_rag_dense.py           # fast, no model download (uses a fake encoder)
    python3 tests/test_rag_dense.py --real    # also checks the real embedding model (downloads it once)

Expected interface:
    mean_pool(last_hidden, attention_mask) -> (batch, hidden) tensor
    Encoder(model_name=..., device=None, batch_size=64)
        .model_name
        .encode(texts) -> (len(texts), dim) float tensor on CPU, every row L2-normalised
    DenseIndex(chunks, encoder, cache_path=None)
        .embeddings  -> (len(chunks), dim) tensor
        .search(query, k=5) -> list[tuple[Chunk, float]]   best first (cosine similarity)
"""
import re
import sys
import tempfile
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import Chunk
from rag.dense import mean_pool, DenseIndex


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        check.failed += 1
check.failed = 0


class FakeEncoder:
    """Bag of words hashed into 64 dims and normalised. Same interface as Encoder,
    so DenseIndex can be tested without downloading a model. Counts what it encodes."""
    model_name = "fake-bow-64"
    dim = 64

    def __init__(self):
        self.texts_encoded = 0

    def encode(self, texts):
        self.texts_encoded += len(texts)
        out = torch.zeros(len(texts), self.dim)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        return F.normalize(out, dim=1)


def make(texts):
    return [Chunk(chunk_id=f"doc#{i}", source="doc", text=t, n_tokens=0) for i, t in enumerate(texts)]


def ids(results):
    return [c.chunk_id for c, _ in results]


# 1. mean pooling averages only the real tokens, padding is ignored
hidden = torch.tensor([[[1., 2.], [3., 4.], [100., 100.]],      # 2 real tokens + 1 padding
                       [[5., 5.], [7., 9.], [9., 13.]]])        # 3 real tokens
mask = torch.tensor([[1, 1, 0],
                     [1, 1, 1]])
pooled = mean_pool(hidden, mask)
check(pooled.shape == (2, 2), f"mean_pool shape (batch, hidden): {tuple(pooled.shape)}")
check(torch.allclose(pooled[0], torch.tensor([2., 3.])), f"padding is ignored: {pooled[0].tolist()} == [2, 3]")
check(torch.allclose(pooled[1], torch.tensor([7., 9.])), f"all real tokens averaged: {pooled[1].tolist()} == [7, 9]")

# 2. DenseIndex with the fake encoder
corpus = make([
    "Paris is the capital and largest city of France.",
    "Berlin is the capital of Germany.",
    "The Eiffel Tower is a wrought-iron tower in Paris.",
    "Lincoln was the 16th president of the United States.",
    "Kangaroos are marsupials that live in Australia.",
])
enc = FakeEncoder()
index = DenseIndex(corpus, enc)
check(enc.texts_encoded == len(corpus), "every chunk is encoded once when the index is built")
check(tuple(index.embeddings.shape) == (5, FakeEncoder.dim), f"embeddings shape {tuple(index.embeddings.shape)}")
check(torch.allclose(index.embeddings.norm(dim=1), torch.ones(5)), "stored embeddings are L2-normalised")

res = index.search("Kangaroos are marsupials that live in Australia.", k=3)
check(ids(res)[0] == "doc#4", f"a chunk's own text finds it first: {ids(res)}")
check(abs(res[0][1] - 1.0) < 1e-5, f"identical text -> cosine similarity 1 ({res[0][1]:.4f})")
check(all(isinstance(c, Chunk) and isinstance(s, float) for c, s in res), "results are (Chunk, float) pairs")
check([s for _, s in res] == sorted((s for _, s in res), reverse=True), "scores are sorted, best first")
check(all(-1.0 - 1e-5 <= s <= 1.0 + 1e-5 for _, s in res), "scores are cosine similarities in [-1, 1]")
check(len(index.search("capital", k=2)) == 2, "k limits the number of results")
check(len(index.search("capital", k=100)) == len(corpus), "k larger than the corpus -> every chunk once")

# 3. cache: the second build loads the embeddings instead of encoding again
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "emb.pt"
    DenseIndex(corpus, FakeEncoder(), cache_path=path)
    check(path.exists(), "cache file is written")

    enc2 = FakeEncoder()
    cached = DenseIndex(corpus, enc2, cache_path=path)
    check(enc2.texts_encoded == 0, "second build with the same chunks loads the cache (nothing encoded)")
    check(torch.allclose(cached.embeddings, index.embeddings), "cached embeddings equal the computed ones")

    enc3 = FakeEncoder()
    DenseIndex(corpus[:3], enc3, cache_path=path)
    check(enc3.texts_encoded == 3, "different chunks -> cache is ignored and rebuilt")

    class OtherModel(FakeEncoder):
        model_name = "another-model"
    enc4 = OtherModel()
    DenseIndex(corpus[:3], enc4, cache_path=path)
    check(enc4.texts_encoded == 3, "different model name -> cache is ignored and rebuilt")

# 4. optional: the real model understands meaning, not only shared words
if "--real" in sys.argv:
    from rag.dense import Encoder
    real = Encoder()
    e = real.encode(["Who killed Abraham Lincoln?",
                     "John Wilkes Booth shot the president at Ford's Theatre.",
                     "Kangaroos are marsupials that live in Australia."])
    check(e.shape[0] == 3 and e.device.type == "cpu", f"Encoder.encode shape {tuple(e.shape)} on cpu")
    check(torch.allclose(e.norm(dim=1), torch.ones(3), atol=1e-4), "Encoder output is L2-normalised")
    s_booth, s_kanga = float(e[0] @ e[1]), float(e[0] @ e[2])
    check(s_booth > s_kanga + 0.2,
          f"'killed' finds 'shot' without a shared keyword ({s_booth:.2f} vs {s_kanga:.2f})")
    batch = real.encode(["short", "a much longer sentence that needs more padding tokens than the first"])
    alone = real.encode(["short"])
    check(torch.allclose(batch[0], alone[0], atol=1e-4), "padding in a batch does not change an embedding")

print("\n%s" % ("ALL TESTS PASSED" if check.failed == 0 else "%d TEST(S) FAILED" % check.failed))
sys.exit(1 if check.failed else 0)
