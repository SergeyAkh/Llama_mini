"""Step 7: does the model answer from the passages? Measures the final answers, not retrieval.

Two test sets:
  squad  the SQuAD validation examples built for step 6 (dataset/get_rag_data.py): the context is
         given, so this measures only the model. Per kind of example:
           answer          correct = the reference span appears in the reply;  also: how often it
                           refuses although the answer is in the context (over-refusal)
           idk_*           correct = the reply says it does not know
  wiki   the Wikipedia test questions with a text answer, passages from the real retriever
         (rag/pipeline.py), compared with the same model WITHOUT passages.

Run from the project root:
    python -m rag.eval_answers                          # newest model (llama_rag), squad, 200 examples
    python -m rag.eval_answers --model llama --n 200    # the chat model before step 6, for comparison
    python -m rag.eval_answers --set wiki --n 100       # Wikipedia questions, with and without RAG
    python -m rag.eval_answers --show 5                 # also print 5 replies of each kind
"""
import argparse
import re
import time
from collections import defaultdict

from rag.eval_retrieval import normalize

ASSISTANT_HEADER = "<|im_start|>assistant\n"
IDK_PATTERNS = re.compile(r"\b(don'?t|do not|doesn'?t|does not) (know|contain|mention|say)|\bnot (mentioned|stated|given)\b|\bno information\b", re.I)


def is_idk(reply):
    return bool(IDK_PATTERNS.search(reply))


def contains(reply, answer):
    """Whole-word match after normalising ('The U.S.' -> 'the u s')."""
    return f" {normalize(answer)} " in f" {normalize(reply)} "


def load_named_model(name, device, tokenizer):
    import srs.inference.inference as inf
    inf.MODEL_NAMES = (name,)                 # load exactly this model, no fallback
    return inf.load_model(device, tokenizer)


def _generate(model, tokenizer, device, prompt, max_new_tokens=48):
    from srs.inference.help import generate
    return generate(model, tokenizer, device, prompt, max_new_tokens=max_new_tokens,
                    temperature=0.0, repetition_penalty=1.1)


# ----------------------------------------------------------------------------- squad
def eval_squad(model, tokenizer, device, n, show=0):
    from dataset.get_rag_data import get_rag_data, IDK
    _, val = get_rag_data(tokenizer)          # cached CSV from step 6
    # take n rows with the same mix of kinds as the whole validation set
    import pandas as pd
    val = pd.concat([val[val["kind"] == kind].head(max(1, round(n * share)))
                     for kind, share in val["kind"].value_counts(normalize=True).items()])

    stats = defaultdict(lambda: {"n": 0, "correct": 0, "idk": 0})
    examples = defaultdict(list)
    start = time.perf_counter()
    for text, kind in zip(val["text"], val["kind"]):
        cut = text.index(ASSISTANT_HEADER) + len(ASSISTANT_HEADER)
        prompt, reference = text[:cut], text[cut:].replace("<|im_end|>", "").strip()
        reply = _generate(model, tokenizer, device, prompt)
        idk = is_idk(reply)
        correct = idk if reference == IDK else (contains(reply, reference) and not idk)
        s = stats[kind]
        s["n"] += 1
        s["correct"] += correct
        s["idk"] += idk
        question = prompt.split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        examples[kind].append((question, reference, reply, correct))
    secs = time.perf_counter() - start

    total = sum(s["n"] for s in stats.values())
    print(f"\nSQuAD validation: {total} examples, {secs / total:.2f} s/example (greedy)")
    print(f"  {'kind':<16}{'n':>5}{'correct':>10}{'says IDK':>10}")
    for kind in ("answer", "idk_impossible", "idk_removed"):
        s = stats.get(kind)
        if s:
            print(f"  {kind:<16}{s['n']:>5}{s['correct'] / s['n']:>10.1%}{s['idk'] / s['n']:>10.1%}")
    if "answer" in stats:
        print("  (for 'answer', 'says IDK' is over-refusal: the answer WAS in the context)")
    for kind, rows in examples.items():
        for q, ref, reply, ok in rows[:show]:
            print(f"\n  [{kind}] {'OK ' if ok else 'BAD'} Q: {q}\n      expected: {ref}\n      reply:    {reply}")
    return stats


# ----------------------------------------------------------------------------- wiki
def eval_wiki(model, tokenizer, device, n, show=0):
    from rag.eval_retrieval import load_eval_questions
    from rag.pipeline import build_wiki_retriever
    from rag.prompt import build_rag_prompt
    from dataset.chat_format import build_prompt

    questions = load_eval_questions()[:n]
    retriever = build_wiki_retriever(tokenizer, kind="hybrid")
    res = {"rag": {"correct": 0, "idk": 0}, "no_rag": {"correct": 0, "idk": 0}}
    shown = 0
    for q in questions:
        chunks = [c for c, _ in retriever.search(q["question"], k=5)]
        rag_prompt, used = build_rag_prompt(q["question"], chunks, tokenizer)
        replies = {"rag": _generate(model, tokenizer, device, rag_prompt),
                   "no_rag": _generate(model, tokenizer, device, build_prompt([("user", q["question"])]))}
        for mode, reply in replies.items():
            res[mode]["correct"] += contains(reply, q["answer"])
            res[mode]["idk"] += is_idk(reply)
        if shown < show:
            in_ctx = any(contains(c.text, q["answer"]) for c in used)
            print(f"\n  Q: {q['question']}  (expected: {q['answer']}; in context: {in_ctx})"
                  f"\n     RAG:    {replies['rag']}\n     no RAG: {replies['no_rag']}")
            shown += 1

    print(f"\nWikipedia questions: {len(questions)} with a text answer")
    for mode, r in res.items():
        print(f"  {mode:<7} correct {r['correct'] / len(questions):6.1%}   says IDK {r['idk'] / len(questions):6.1%}")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="llama_rag", help="checkpoint name: llama_rag (step 6) or llama (chat)")
    parser.add_argument("--set", default="squad", choices=("squad", "wiki", "both"))
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--show", type=int, default=0, help="print this many example replies per kind")
    args = parser.parse_args()

    from srs.training.help_func import get_device, get_tokenizer
    device, tokenizer = get_device(), get_tokenizer()
    model = load_named_model(args.model, device, tokenizer)
    if args.set in ("squad", "both"):
        eval_squad(model, tokenizer, device, args.n, args.show)
    if args.set in ("wiki", "both"):
        eval_wiki(model, tokenizer, device, args.n, args.show)
