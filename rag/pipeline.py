"""Build the Wikipedia retrievers in one place, so the chat (srs/inference) and the
evaluation (rag/eval_retrieval.py) use exactly the same chunks and the same embedding cache.
"""
from pathlib import Path

from srs.LLM.config import Config
import hashlib

EMBEDDINGS_DIR = Config.PROJECT_ROOT / "dataset" / "data" / "embeddings"    # git-ignored

def pdf_fingerprint(paths) -> str:
    """Short hash of the PDFs' contents, so an edited PDF gets new embeddings."""
    h = hashlib.sha1()
    for path in sorted(Path(p) for p in paths):
        h.update(path.name.encode())          # file boundary + identity
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):   # 1 MB at a time
                h.update(chunk)
    return h.hexdigest()[:10]

def pdf_cache_path(paths, model_name, max_tokens, overlap):
    """Like dense_cache_path, but named after the PDFs instead of 'wiki'."""
    model = model_name.split("/")[-1]
    fingerprint = pdf_fingerprint(paths)
    return EMBEDDINGS_DIR / f"pdf_{fingerprint}_{model}_{max_tokens}_{overlap}.pt"


def build_pdf_chunks(paths, tokenizer, max_tokens=128, overlap=32):
    from rag.chunking import chunk_documents
    from rag.pdf_loader import load_pdfs
    paths = list(paths)
    docs = load_pdfs(paths)
    chunks = chunk_documents(docs, tokenizer, max_tokens=max_tokens, overlap=overlap)
    if not chunks:
        raise ValueError(
            f"No text chunks from {len(paths)} PDF(s): "
            "the list is empty, or every file was skipped (scanned, no text layer)."
        )
    return chunks

def build_pdf_retriever(paths, tokenizer, kind="hybrid", max_tokens=128, overlap=32):
    """Chunk one or more PDFs and build one retriever over them."""
    if kind not in {"bm25", "dense", "hybrid"}:
        raise ValueError(f"unknown retriever kind: {kind!r}")

    paths = list(paths)
    chunks = build_pdf_chunks(paths, tokenizer, max_tokens=max_tokens, overlap=overlap)

    if kind == "bm25":
        return build_bm25(chunks)

    from rag.dense import MODEL_NAME
    from rag.hybrid import HybridIndex
    cache = pdf_cache_path(paths, MODEL_NAME, max_tokens, overlap)
    dense = build_dense(chunks, cache_path=cache)

    if kind == "dense":
        return dense
    return HybridIndex([build_bm25(chunks), dense])     # reuse the dense index, no second encoding


def dense_cache_path(model_name, max_tokens, overlap):
    """Chunk ids stay the same when max_tokens / overlap change but the texts do not,
    so the chunk settings are part of the file name."""
    model = model_name.split("/")[-1]
    return EMBEDDINGS_DIR / f"wiki_{model}_{max_tokens}_{overlap}.pt"


def build_wiki_chunks(tokenizer, max_tokens=128, overlap=32):
    from rag.chunking import chunk_documents
    from rag.wiki_corpus import load_wiki_documents
    return chunk_documents(load_wiki_documents(), tokenizer, max_tokens=max_tokens, overlap=overlap)


def build_bm25(chunks, max_tokens=128, overlap=32):
    from rag.bm25 import BM25Index
    return BM25Index(chunks)


def build_dense(chunks, max_tokens=128, overlap=32, cache_path=None):
    from rag.dense import DenseIndex, Encoder
    encoder = Encoder()
    cache_path = cache_path or dense_cache_path(encoder.model_name, max_tokens, overlap)
    return DenseIndex(chunks, encoder,
                      cache_path=cache_path)


def build_hybrid(chunks, max_tokens=128, overlap=32):
    from rag.hybrid import HybridIndex
    return HybridIndex([build_bm25(chunks, max_tokens, overlap),
                        build_dense(chunks, max_tokens, overlap)])


BUILDERS = {"bm25": build_bm25, "dense": build_dense, "hybrid": build_hybrid}


def build_wiki_retriever(tokenizer, kind="hybrid", max_tokens=128, overlap=32):
    """Chunk the Wikipedia passages and build one retriever over them."""
    chunks = build_wiki_chunks(tokenizer, max_tokens, overlap)
    return BUILDERS[kind](chunks, max_tokens, overlap)
