# inference.py
"""Chat with the fine-tuned SmolLM2 (Llama architecture) in the terminal.

Run from the project root:
    python -m srs.inference.inference

With USE_RAG = True every question first retrieves Wikipedia passages (BM25 + dense, see rag/)
and puts the best ones into a system message; the sources are printed under each answer.
Commands: 'rag' switches retrieval on/off, 'clear' clears the history, 'exit' quits.

The adapter type (None / LoRA / DoRA) and its rank r are read from the checkpoint itself,
so they always match what was trained. Only LORA_ALPHA has to match training by hand.
"""
import torch

from srs.LLM.config import Config
from srs.training.help_func import get_device, get_tokenizer
from srs.inference.help import generate
from model.Llama_full_model import LlamaManager
from rag.prompt import build_rag_prompt

# ---- generation settings
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.7          # 0 = greedy (repeatable answers)
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.1

# ---- must match LORA_ALPHA in srs/training/new_training.py (scaling = alpha / r)
LORA_ALPHA = 32

# checkpoints are tried in this order: the step-6 RAG model first, then the chat model
MODEL_NAMES = ("llama_rag", "llama")
MODEL_TYPE = Config.MODEL_TYPE

# ---- RAG settings
USE_RAG = True              # start with retrieval on ('rag' in the chat switches it)
RETRIEVER = "hybrid"        # "bm25", "dense" or "hybrid"
TOP_K_CHUNKS = 5            # retrieved per question; build_rag_prompt keeps as many as fit
CONTEXT_BUDGET = 300        # tokens for instruction + passages
RAG_MAX_NEW_TOKENS = 150    # 300 context + ~40 question + 150 answer stays under the 512 of training
RAG_HISTORY = 2             # earlier messages kept in RAG mode (the last exchange)

def find_checkpoint():
    """For each name in MODEL_NAMES: the best checkpoint if it exists, otherwise the latest one."""
    tried = []
    for name in MODEL_NAMES:
        best = Config.MODEL_WEIGHTS_PATH / f"checkpoint_{name}_{MODEL_TYPE}_best.pt"
        latest = Config.MODEL_WEIGHTS_PATH / f"checkpoint_{name}_{MODEL_TYPE}.pt"
        for path in (best, latest):
            if path.exists():
                return path
            tried.append(path.name)
    raise FileNotFoundError(f"no checkpoint found ({', '.join(tried)}) in {Config.MODEL_WEIGHTS_PATH}")


def detect_adapter(state_dict):
    """Read the adapter type and rank from the parameter names and shapes in the checkpoint."""
    if any(k.endswith(".magnitude") for k in state_dict):
        adapter = "DoRA"
    elif any(k.endswith(".A") for k in state_dict):
        adapter = "LoRA"
    else:
        return None, None                     # full fine-tune
    a_key = next(k for k in state_dict if k.endswith(".A"))
    r = state_dict[a_key].shape[0]            # A has shape (r, in_features)
    return adapter, r


def load_model(device, tokenizer):
    path = find_checkpoint()
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["model_state"]

    adapter, r = detect_adapter(state)
    manager = LlamaManager(use_lora=adapter, r=r or 8, alpha=LORA_ALPHA, dropout=0.0)
    # inference=True: skip downloading the pretrained weights, the checkpoint contains all of them
    model = manager.get_model(tokenizer=tokenizer, inference=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    info = f"adapter={adapter}" + (f", r={r}, alpha={LORA_ALPHA}" if adapter else "")
    if "val_loss" in checkpoint:
        info += f", val loss {checkpoint['val_loss']:.4f}"
    if "global_step" in checkpoint:
        info += f", step {checkpoint['global_step']}"
    print(f"Loaded {path.name} ({info}) on {device}")
    return model


def retrieval_query(question, history):
    """The question plus the previous user message, so a follow-up like
    'Did his mother die of pneumonia?' still searches for the person asked about before."""
    previous = [text for role, text in history if role == "user"]
    return f"{previous[-1]} {question}" if previous else question


def print_sources(used, scores):
    for i, chunk in enumerate(used, start=1):
        preview = chunk.text[:70].replace("\n", " ")
        print(f"   [{i}] {chunk.chunk_id} ({scores[chunk.chunk_id]:.3f})  {preview}...")


def main():
    device = get_device()
    tokenizer = get_tokenizer()
    model = load_model(device, tokenizer)

    retriever = None
    rag_on = USE_RAG

    def get_retriever():
        nonlocal retriever
        if retriever is None:                 # built once, the first time it is needed
            from rag.pipeline import build_wiki_retriever
            print(f"Building the {RETRIEVER} retriever over the Wikipedia passages...")
            retriever = build_wiki_retriever(tokenizer, kind=RETRIEVER)
        return retriever

    if rag_on:
        get_retriever()

    print(f"Chat started (RAG {'on' if rag_on else 'off'}). "
          "Type 'rag' to switch retrieval, 'clear' to clear history, 'exit' to quit.\n")
    history = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "clear":
            history.clear()
            print("Conversation history erased. Starting fresh!\n")
            continue
        if user_input.lower() == "rag":
            rag_on = not rag_on
            if rag_on:
                get_retriever()
            print(f"RAG {'on' if rag_on else 'off'}\n")
            continue

        if rag_on:
            results = get_retriever().search(retrieval_query(user_input, history), k=TOP_K_CHUNKS)
            scores = {chunk.chunk_id: score for chunk, score in results}
            prompt, used = build_rag_prompt(user_input, [chunk for chunk, _ in results], tokenizer,
                                            history=history[-RAG_HISTORY:] if RAG_HISTORY else [],
                                            context_budget=CONTEXT_BUDGET)
            answer = generate(model, tokenizer, device, prompt,
                              max_new_tokens=RAG_MAX_NEW_TOKENS, temperature=TEMPERATURE,
                              top_k=TOP_K, top_p=TOP_P, repetition_penalty=REPETITION_PENALTY)
            print(f"Bot: {answer}")
            print_sources(used, scores)
            print()
        else:
            # the history is formatted with the same ChatML template as the training data
            answer = generate(model, tokenizer, device, history + [("user", user_input)],
                              max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                              top_k=TOP_K, top_p=TOP_P, repetition_penalty=REPETITION_PENALTY)
            print(f"Bot: {answer}\n")

        # only the plain question and answer go into the history, never the passages:
        # the context is retrieved again for every question
        history.append(("user", user_input))
        history.append(("assistant", answer))


if __name__ == "__main__":
    main()
