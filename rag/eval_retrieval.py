"""Measure how often a retriever finds the passage that contains the answer.

Works with any retriever that has  search(query, k) -> [(Chunk, score), ...]  so the same
numbers can compare BM25 (step 2), dense retrieval (step 3) and the hybrid (step 4).

How a question is scored: the dataset does not say which passage holds the answer, so a
question counts as a hit@k when its answer text appears (as whole words) in one of the top-k
chunks. Yes/no questions cannot be scored this way and are left out.

Run from the project root:
    python -m rag.eval_retrieval                 # BM25 on the Wikipedia chunks
    python -m rag.eval_retrieval --misses 10     # also print 10 questions it got wrong
    python -m rag.eval_retrieval --retriever bm25 dense hybrid   # compare all three
"""
import argparse
import re
import time

YES_NO = {"yes", "no"}


def normalize(text):
    """Lowercase words and numbers joined by single spaces: 'The U.S. Note!' -> 'the u s note'."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def contains_answer(chunk_text, answer):
    """Whole-word match, so the answer '1832' does not match '18320'."""
    return f" {answer} " in f" {normalize(chunk_text)} "


def load_eval_questions():
    """Questions with a text answer: yes/no and empty answers are dropped."""
    from rag.wiki_corpus import load_wiki_questions
    out = []
    for q in load_wiki_questions():
        answer = normalize(q["answer"])
        if answer and answer not in YES_NO:
            out.append({**q, "answer_norm": answer})
    return out


def answerable(questions, chunks):
    """Questions whose answer text appears in at least one chunk: the best any retriever can do
    under this scoring. The others are paraphrased answers that never match exactly."""
    texts = [f" {normalize(c.text)} " for c in chunks]
    return [q for q in questions if any(f" {q['answer_norm']} " in t for t in texts)]


def evaluate(retriever, questions, ks=(1, 3, 5, 10)):
    """hit@k for every k, MRR and speed. Also returns the misses at the largest k."""
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    reciprocal_ranks = 0.0
    misses = []

    start = time.perf_counter()
    for q in questions:
        results = retriever.search(q["question"], k=max_k)
        rank = next((i + 1 for i, (chunk, _) in enumerate(results)
                     if contains_answer(chunk.text, q["answer_norm"])), None)
        if rank is None:
            misses.append((q, results))
            continue
        reciprocal_ranks += 1 / rank
        for k in ks:
            if rank <= k:
                hits[k] += 1
    elapsed = time.perf_counter() - start

    n = len(questions)
    return {
        "n": n,
        "hit": {k: hits[k] / n for k in ks},
        "mrr": reciprocal_ranks / n,          # 1 if always first, 0.5 if always second, ...
        "ms_per_query": 1000 * elapsed / n,
        "misses": misses,
    }


def print_report(name, report, n_answerable=None):
    print(f"\n{name}: {report['n']} questions, {report['ms_per_query']:.1f} ms/query")
    for k, rate in report["hit"].items():
        line = f"  hit@{k:<3} {rate:6.1%}"
        if n_answerable:
            line += f"   ({rate * report['n'] / n_answerable:6.1%} of the {n_answerable} answerable)"
        print(line)
    print(f"  MRR     {report['mrr']:.3f}")


def print_misses(report, n=10):
    print(f"\nFirst {n} misses (answer not in any of the top results):")
    for q, results in report["misses"][:n]:
        print(f"\n  Q: {q['question']}\n  A: {q['answer']}")
        for chunk, score in results[:2]:
            print(f"     {score:6.2f}  {chunk.chunk_id}: {chunk.text[:100]}...")


# retrievers to compare: the builders live in rag/pipeline.py, shared with the chat
def _retrievers():
    from rag.pipeline import BUILDERS
    return BUILDERS


RETRIEVERS = ("bm25", "dense", "hybrid")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retriever", nargs="+", default=["bm25"], choices=RETRIEVERS)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--misses", type=int, default=0, help="print this many failed questions")
    args = parser.parse_args()

    from srs.training.help_func import get_tokenizer
    from rag.pipeline import build_wiki_chunks

    chunks = build_wiki_chunks(get_tokenizer(), args.max_tokens, args.overlap)
    questions = load_eval_questions()
    n_ok = len(answerable(questions, chunks))
    print(f"{len(chunks)} chunks, {len(questions)} questions with a text answer, "
          f"{n_ok} of them answerable (answer text appears in some chunk)")

    for name in args.retriever:
        t = time.perf_counter()
        retriever = _retrievers()[name](chunks, args.max_tokens, args.overlap)
        print(f"\nbuilt {name} in {time.perf_counter() - t:.2f}s")
        report = evaluate(retriever, questions)
        print_report(name, report, n_ok)
        if args.misses:
            print_misses(report, args.misses)
