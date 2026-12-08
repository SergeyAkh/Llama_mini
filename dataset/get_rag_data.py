"""Training data for step 6: teach the model to answer from the retrieved passages.

Source: SQuAD v2 (rajpurkar/squad_v2) - Wikipedia paragraphs with crowd-written questions whose
answers are spans of the paragraph; about a third of the questions have NO answer in it.

Every example has exactly the shape of a RAG prompt in the chat:
    system:    RAG_INSTRUCTION + numbered passages   (rag.prompt.build_system_message)
    user:      the question
    assistant: the answer span, or "I don't know."
The passages are chunks made by rag/chunking.py with the same settings as the Wikipedia index,
so a training passage looks like a retrieved one. Three kinds of examples:
    answer          the chunk with the answer + 1-2 distractors, in random order
    idk_impossible  a SQuAD v2 question without an answer in its paragraph   -> "I don't know."
    idk_removed     an answerable question whose answer chunk was taken out  -> "I don't know."
Distractors: one chunk from another paragraph of the same article (similar topic, like a
retrieval near-miss) and/or chunks from different articles.
Passage length: retrieved Wikipedia passages are often a single sentence, so every passage is
shortened at random to 1-2 sentences (P_SHORT) or 3-4 sentences (P_MEDIUM), or kept as a full
chunk; the answer passage always keeps the sentence with the answer. Short passages leave room
for more distractors (up to MAX_DISTRACTORS), as many as fit into the 300-token budget.

Train examples come from the SQuAD train split, validation examples from its validation split
(different articles, so no leakage). Results are cached as CSV next to the chat data.

Try it from the project root:
    python -m dataset.get_rag_data
"""
import json
import os
import random
from collections import defaultdict

import pandas as pd

from srs.LLM.config import Config
from dataset.chat_format import clean_text, format_message, format_turn
from rag.chunking import Chunk, SENTENCE_SPLIT, chunk_text
from rag.prompt import build_system_message

HF_REPO = "rajpurkar/squad_v2"
SQUAD_DIR = Config.DATA_RAW_PATH / "squad_v2"
IDK = "I don't know."

N_TRAIN = 16000
N_VAL = 1000
P_IMPOSSIBLE = 0.15      # share of examples that are SQuAD v2 unanswerable questions
P_REMOVED = 0.10         # share of examples whose answer chunk is removed
MAX_DISTRACTORS = 4      # as many as fit into the budget; full chunks leave room for 1-2
P_SHORT, P_MEDIUM = 0.35, 0.25   # passage shortened to 1-2 / 3-4 sentences; the rest stay full chunks
CONTEXT_BUDGET = 300     # same as srs/inference/inference.py
MAX_TOKENS, OVERLAP = 128, 32   # same chunking as the Wikipedia index (rag/pipeline.py)
SEED = 42


# ----------------------------------------------------------------------------- download
def download_squad():
    """Both splits as JSON lines: {id, title, context, question, answers: [str, ...]}."""
    paths = {split: SQUAD_DIR / f"{split}.jsonl" for split in ("train", "validation")}
    if all(p.exists() for p in paths.values()):
        return paths
    from datasets import load_dataset          # only needed for the first download
    SQUAD_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(HF_REPO)
    for split, path in paths.items():
        with open(path, "w", encoding="utf-8") as f:
            for row in ds[split]:
                f.write(json.dumps({"id": row["id"], "title": row["title"], "context": row["context"],
                                    "question": row["question"], "answers": row["answers"]["text"]},
                                   ensure_ascii=False) + "\n")
        print(f"[squad] {split}: {len(ds[split])} questions -> {path}")
    return paths


def load_squad(split):
    with open(download_squad()[split], encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----------------------------------------------------------------------------- building
class _Passages:
    """Chunks paragraphs on demand (only the ones that are used) and picks distractors."""

    def __init__(self, rows, tokenizer, rng):
        self.tokenizer, self.rng = tokenizer, rng
        self.paragraphs = defaultdict(list)                     # title -> unique contexts
        for r in rows:
            if r["context"] not in self.paragraphs[r["title"]]:
                self.paragraphs[r["title"]].append(r["context"])
        self.titles = sorted(self.paragraphs)
        self._cache = {}

    def chunks(self, title, context):
        key = (title, context)
        if key not in self._cache:
            self._cache[key] = chunk_text(clean_text(context), title, self.tokenizer,
                                          max_tokens=MAX_TOKENS, overlap=OVERLAP)
        return self._cache[key]

    def same_article(self, title, context):
        others = [c for c in self.paragraphs[title] if c != context]
        return self.rng.choice(self.chunks(title, self.rng.choice(others))) if others else None

    def other_article(self, title):
        other = self.rng.choice(self.titles)
        while other == title and len(self.titles) > 1:
            other = self.rng.choice(self.titles)
        return self.rng.choice(self.chunks(other, self.rng.choice(self.paragraphs[other])))

    def distractors(self, title, context, n):
        picks = [self.same_article(title, context), self.other_article(title)]
        picks = [p for p in picks if p is not None]
        while len(picks) < n:
            picks.append(self.other_article(title))
        self.rng.shuffle(picks)
        return picks[:n]


def _shorten(chunk, rng, answer=None):
    """A random window of 1-2 or 3-4 sentences of the chunk (or the full chunk).
    With `answer`, the window always contains the sentence with the answer."""
    r = rng.random()
    if r < P_SHORT:
        n_sent = rng.randint(1, 2)
    elif r < P_SHORT + P_MEDIUM:
        n_sent = rng.randint(3, 4)
    else:
        return chunk
    sents = [x for x in SENTENCE_SPLIT.split(chunk.text) if x.strip()]
    if len(sents) <= n_sent:
        return chunk
    if answer is None:
        start = rng.randint(0, len(sents) - n_sent)
    else:
        hit = next((i for i, x in enumerate(sents) if answer in x), None)
        if hit is None:                         # answer spans two sentences: keep the chunk
            return chunk
        start = rng.randint(max(0, hit - n_sent + 1), min(hit, len(sents) - n_sent))
    return Chunk(chunk.chunk_id, chunk.source, " ".join(sents[start:start + n_sent]), 0)


def _n_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def _fit(passages, keep, tokenizer, rng):
    """Random order, then drop distractors (never `keep`) until the system message fits."""
    passages = list(passages)
    rng.shuffle(passages)
    while _n_tokens(tokenizer, build_system_message(passages)) > CONTEXT_BUDGET:
        droppable = [p for p in passages if p is not keep]
        if not droppable:
            return None
        passages.remove(droppable[-1])
    return passages


def _example(question, answer, passages, title, kind):
    text = (format_message("system", build_system_message(passages))
            + format_turn(clean_text(question), clean_text(answer)))
    return {"text": text, "source": "squad", "group": f"squad_{title}", "n_turns": 1, "kind": kind}


def build_examples(rows, tokenizer, n, seed=SEED):
    rng = random.Random(seed)
    pool = _Passages(rows, tokenizer, rng)
    answerable = [r for r in rows if r["answers"]]
    impossible = [r for r in rows if not r["answers"]]
    rng.shuffle(answerable)
    rng.shuffle(impossible)

    want = {"idk_impossible": round(n * P_IMPOSSIBLE), "idk_removed": round(n * P_REMOVED)}
    want["answer"] = n - want["idk_impossible"] - want["idk_removed"]
    out = {k: [] for k in want}

    # unanswerable SQuAD v2 questions: a chunk of their own paragraph (looks relevant, has no answer)
    for r in impossible:
        if len(out["idk_impossible"]) >= want["idk_impossible"]:
            break
        own = _shorten(rng.choice(pool.chunks(r["title"], r["context"])), rng)
        extra = [_shorten(d, rng) for d in
                 pool.distractors(r["title"], r["context"], rng.randint(0, MAX_DISTRACTORS - 1))]
        passages = _fit([own] + extra, own, tokenizer, rng)
        if passages:
            out["idk_impossible"].append(_example(r["question"], IDK, passages, r["title"], "idk_impossible"))

    # answerable questions: with the answer chunk, or (P_REMOVED) without it
    for r in answerable:
        need_answer = len(out["answer"]) < want["answer"]
        need_removed = len(out["idk_removed"]) < want["idk_removed"]
        if not (need_answer or need_removed):
            break
        answer = clean_text(r["answers"][0])
        gold = next((c for c in pool.chunks(r["title"], r["context"]) if answer in c.text), None)
        if gold is None:                       # answer cut across two chunks: skip
            continue
        gold = _shorten(gold, rng, answer)
        distractors = [_shorten(d, rng) for d in
                       pool.distractors(r["title"], r["context"], rng.randint(1, MAX_DISTRACTORS))]

        removed = need_removed and (not need_answer or rng.random() < P_REMOVED / (1 - P_IMPOSSIBLE))
        if removed:
            if any(answer in d.text for d in distractors):
                continue                       # a distractor happens to contain the answer
            passages = _fit(distractors, None, tokenizer, rng)
            if passages:
                out["idk_removed"].append(_example(r["question"], IDK, passages, r["title"], "idk_removed"))
        else:
            passages = _fit([gold] + distractors, gold, tokenizer, rng)
            if passages:
                out["answer"].append(_example(r["question"], answer, passages, r["title"], "answer"))

    for kind, rows_k in out.items():
        if len(rows_k) < want[kind]:
            print(f"[squad] warning: only {len(rows_k)} of {want[kind]} '{kind}' examples")
    examples = [e for rows_k in out.values() for e in rows_k]
    rng.shuffle(examples)
    return pd.DataFrame(examples)


# ----------------------------------------------------------------------------- public API
def get_rag_data(tokenizer, n_train=N_TRAIN, n_val=N_VAL, force_rebuild=False):
    """(train_df, val_df) with columns text, source, group, n_turns, kind - same columns as
    dataset.get_prep_data, so the rows can be mixed with the chat data."""
    tag = (f"squad_{n_train}_{n_val}_{MAX_TOKENS}_{OVERLAP}_{CONTEXT_BUDGET}"
           f"_d{MAX_DISTRACTORS}_s{round(P_SHORT * 100)}_m{round(P_MEDIUM * 100)}")
    p_tr = os.path.join(Config.PREPROC_DS, f"train_{tag}.csv")
    p_val = os.path.join(Config.PREPROC_DS, f"val_{tag}.csv")
    if os.path.exists(p_tr) and os.path.exists(p_val) and not force_rebuild:
        return pd.read_csv(p_tr), pd.read_csv(p_val)

    os.makedirs(Config.PREPROC_DS, exist_ok=True)
    train = build_examples(load_squad("train"), tokenizer, n_train, seed=SEED)
    val = build_examples(load_squad("validation"), tokenizer, n_val, seed=SEED + 1)
    train.to_csv(p_tr, index=False)
    val.to_csv(p_val, index=False)
    print(f"[squad] built {tag}: train {len(train)}, val {len(val)}")
    print(train["kind"].value_counts().to_string())
    n_pass = train["text"].str.count(r"\n\[\d+\] ")
    print(f"passages per example: {n_pass.value_counts().sort_index().to_dict()}")
    return train, val


if __name__ == "__main__":
    from srs.training.help_func import get_tokenizer
    tok = get_tokenizer()
    train, val = get_rag_data(tok)
    lengths = [_n_tokens(tok, t) for t in train["text"].head(500)]
    print(f"\ntokens per example (first 500): max {max(lengths)}, avg {sum(lengths) / len(lengths):.0f}")
    for kind in ("answer", "idk_impossible", "idk_removed"):
        print(f"\n===== {kind}\n{train[train['kind'] == kind]['text'].iloc[0]}")
