"""The knowledge base for the RAG layer: a small Wikipedia subset.

Dataset: rag-datasets/rag-mini-wikipedia on Hugging Face
    config "text-corpus",     split "passages" -> about 3.2k Wikipedia passages
    config "question-answer", split "test"     -> about 900 questions with answers (used for evaluation)

The first call downloads both and saves them as JSON lines in srs/dataset/data/raw/wiki_mini/
(git-ignored), later calls only read those files.

Try it from the project root:
    python -m rag.wiki_corpus
"""
import json
from pathlib import Path

from srs.LLM.config import Config
from dataset.chat_format import clean_text

HF_REPO = "rag-datasets/rag-mini-wikipedia"
WIKI_DIR = Config.DATA_RAW_PATH / "wiki_mini"
PASSAGES_FILE = WIKI_DIR / "passages.jsonl"
QUESTIONS_FILE = WIKI_DIR / "questions.jsonl"


def _pick(row, *names):
    """First present column out of `names` (keeps the loader working if a column is renamed)."""
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    raise KeyError(f"none of {names} in columns {list(row)}")


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_wiki(force=False):
    """Download passages and questions once and cache them as JSON lines."""
    if PASSAGES_FILE.exists() and QUESTIONS_FILE.exists() and not force:
        return
    from datasets import load_dataset          # only needed for the download

    WIKI_DIR.mkdir(parents=True, exist_ok=True)

    passages = load_dataset(HF_REPO, "text-corpus", split="passages")
    print(f"passages columns: {passages.column_names}, rows: {len(passages)}")
    _write_jsonl(PASSAGES_FILE, (
        {"id": str(_pick(row, "id")), "text": clean_text(_pick(row, "passage", "text"))}
        for row in passages
    ))

    questions = load_dataset(HF_REPO, "question-answer", split="test")
    print(f"questions columns: {questions.column_names}, rows: {len(questions)}")
    _write_jsonl(QUESTIONS_FILE, (
        {"id": str(_pick(row, "id")),
         "question": clean_text(_pick(row, "question")),
         "answer": clean_text(_pick(row, "answer"))}
        for row in questions
    ))
    print(f"saved to {WIKI_DIR}")


def load_wiki_documents() -> list[tuple[str, str]]:
    """Passages as (source, text) pairs, the same shape as rag.chunking.load_documents,
    so they go straight into chunk_documents. source = "wiki/<passage id>"."""
    download_wiki()
    return [(f"wiki/{row['id']}", row["text"]) for row in _read_jsonl(PASSAGES_FILE) if row["text"]]


def load_wiki_questions() -> list[dict]:
    """[{"id", "question", "answer"}, ...] for evaluating retrieval and answers later."""
    download_wiki()
    return _read_jsonl(QUESTIONS_FILE)


if __name__ == "__main__":
    from srs.training.help_func import get_tokenizer
    from rag.chunking import chunk_documents

    docs = load_wiki_documents()
    questions = load_wiki_questions()
    chunks = chunk_documents(docs, get_tokenizer(), max_tokens=128, overlap=32)

    from collections import Counter
    sizes = [c.n_tokens for c in chunks]
    split = sum(1 for n in Counter(c.source for c in chunks).values() if n > 1)
    print(f"{len(docs)} passages -> {len(chunks)} chunks "
          f"({split} passages needed more than one chunk), "
          f"tokens min/avg/max = {min(sizes)}/{sum(sizes) / len(sizes):.0f}/{max(sizes)}")
    print(f"{len(questions)} questions\n")
    for q in questions[:5]:
        print(f"Q: {q['question']}\nA: {q['answer']}\n")
    print(f"--- {chunks[0].chunk_id} ({chunks[0].n_tokens} tokens)\n{chunks[0].text}")
