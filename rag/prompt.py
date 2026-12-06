from dataset.chat_format import build_prompt

RAG_INSTRUCTION = ("Answer the question using only the context below. "
                   "If the context does not contain the answer, say you don't know.")

def format_context(chunks) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[{i}] {chunk.text}")
    return "\n\n".join(lines)

def build_system_message(chunks) -> str:
    """The system message of a RAG prompt. Used by the chat AND by the step-6 training data
    (dataset/get_rag_data.py), so the model is trained on exactly the format it is prompted with."""
    return RAG_INSTRUCTION + "\n\nContext:\n" + format_context(chunks)


def build_rag_prompt(question, chunks, tokenizer, history=None, context_budget=300):
    used = []
    for chunk in chunks:
        candidate = used + [chunk]
        system = build_system_message(candidate)
        n = len(tokenizer.encode(system, add_special_tokens=False))
        if n > context_budget:
            break
        used = candidate

    system = build_system_message(used)
    messages = [("system", system)] + list(history or []) + [("user", question)]
    return build_prompt(messages), used
