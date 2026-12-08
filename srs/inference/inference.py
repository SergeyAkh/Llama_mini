# inference.py
"""Chat with the fine-tuned SmolLM2 (Llama architecture) in the terminal.

Run from the project root:
    python -m srs.inference.inference

With USE_RAG = True every question first retrieves Wikipedia passages (BM25 + dense, see rag/)
and puts the best ones into a system message; the sources are printed under each answer.
Commands: 'pdf <path>' answers from a PDF instead (rag/pdf_loader.py), 'wiki' switches back,
'rag' switches retrieval on/off, 'clear' clears the history, 'exit' quits.

The answering itself is in srs/inference/thinker.py (class Thinker), shared with the chat
window (srs/inference/gui.py); this file holds the settings, the model loading and the terminal loop.

The adapter type (None / LoRA / DoRA) and its rank r are read from the checkpoint itself,
so they always match what was trained. Only LORA_ALPHA has to match training by hand.
"""
import torch
from pathlib import Path
from srs.LLM.config import Config
from model.Llama_full_model import LlamaManager

# ---- generation settings
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.7          # normal chat (RAG off); 0 = greedy (repeatable answers)
RAG_TEMPERATURE = 0.0      # answers from passages (RAG on): greedy, the same question gives the same answer
TOP_K = 40
TOP_P = 0.9
REPETITION_PENALTY = 1.1
WIKI = "wiki"
# ---- must match LORA_ALPHA in srs/training/new_training.py (scaling = alpha / r)
LORA_ALPHA = 32

# checkpoints are tried in this order: the RAG model first, then the chat model.
# llama_rag (run 1) is used: run 2 (llama_rag_v2, varied passage lengths) was not better
# on the 508 Wikipedia questions (reading 42.8% vs 45.2%, honest refusal 28.2% vs 32.5%)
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


def print_sources(sources):
    for i, source in enumerate(sources, start=1):
        preview = source.text[:70].replace("\n", " ")
        print(f"   [{i}] {source.chunk_id} ({source.score:.3f})  {preview}...")


def parse_pdf_command(user_input) -> Path | None:
    """'pdf <path>' -> Path, or None if this is not a pdf command.

    Quotes and spaces in the path are fine (Finder's "Copy as Pathname"), '~' is expanded.
    """
    if not user_input.lower().startswith("pdf "):
        return None
    raw = user_input[4:].strip().strip("'\"")
    return Path(raw).expanduser() if raw else None


def main():
    from srs.inference.thinker import Thinker      # here, not at the top: thinker imports this module
    from rag.pdf_loader import NoTextLayerError

    thinker = Thinker()
    print(f"Chat started (RAG {'on' if thinker.rag_on else 'off'}, knowledge base: {thinker.kb_name}). "
          "Commands: 'pdf <path>', 'wiki', 'rag', 'clear', 'exit'.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        command = user_input.lower()

        if command == "exit":
            break
        if command == "clear":
            thinker.clear()
            print("Conversation history erased. Starting fresh!\n")
            continue
        if command == "rag":
            thinker.set_rag(not thinker.rag_on)
            print(f"RAG {'on' if thinker.rag_on else 'off'}\n")
            continue
        if command == WIKI:
            thinker.use_wiki()
            print("Knowledge base: wiki (RAG on, history cleared)\n")
            continue
        pdf_path = parse_pdf_command(user_input)
        if pdf_path is not None:
            try:
                name = thinker.load_pdf(pdf_path)
            except (FileNotFoundError, NoTextLayerError, ValueError) as e:
                print(f"Could not load it: {e}\nStill answering from {thinker.kb_name}.\n")
            else:
                print(f"Knowledge base: {name} (RAG on, history cleared)\n")
            continue

        reply = thinker.ask(user_input)
        print(f"Bot: {reply.answer}")
        print_sources(reply.sources)
        print()


if __name__ == "__main__":
    main()
