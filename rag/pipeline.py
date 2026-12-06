"""Build the Wikipedia retrievers in one place, so the chat (srs/inference) and the
evaluation (rag/eval_retrieval.py) use exactly the same chunks and the same embedding cache.
"""
from srs.LLM.config import Config

EMBEDDINGS_DIR = Config.PROJECT_ROOT / "dataset" / "data" / "embeddings"    # git-ignored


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


def build_dense(chunks, max_tokens=128, overlap=32):
    from rag.dense import DenseIndex, Encoder
    encoder = Encoder()
    return DenseIndex(chunks, encoder,
                      cache_path=dense_cache_path(encoder.model_name, max_tokens, overlap))


def build_hybrid(chunks, max_tokens=128, overlap=32):
    from rag.hybrid import HybridIndex
    return HybridIndex([build_bm25(chunks, max_tokens, overlap),
                        build_dense(chunks, max_tokens, overlap)])


BUILDERS = {"bm25": build_bm25, "dense": build_dense, "hybrid": build_hybrid}


def build_wiki_retriever(tokenizer, kind="hybrid", max_tokens=128, overlap=32):
    """Chunk the Wikipedia passages and build one retriever over them."""
    chunks = build_wiki_chunks(tokenizer, max_tokens, overlap)
    return BUILDERS[kind](chunks, max_tokens, overlap)
