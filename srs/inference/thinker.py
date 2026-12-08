"""Thinker: the chat assistant without any user interface.

Holds the model, the knowledge bases (Wikipedia or PDFs) and the conversation history.
Used by the window (srs/inference/gui.py); the settings and helpers come from
srs/inference/inference.py, so it answers in the same way as the terminal chat.

    thinker = Thinker()
    thinker.load_pdf("CV_Sergei_Akhmadulin.pdf")
    reply = thinker.ask("Which languages does he speak?")
    print(reply.answer, reply.sources)
"""
from dataclasses import dataclass, field
from pathlib import Path

from rag.prompt import build_rag_prompt
from srs.inference.help import generate
from srs.inference.inference import (
    CONTEXT_BUDGET, MAX_NEW_TOKENS, RAG_HISTORY, RAG_MAX_NEW_TOKENS, REPETITION_PENALTY,
    RAG_TEMPERATURE, RETRIEVER, TEMPERATURE, TOP_K, TOP_K_CHUNKS, TOP_P, USE_RAG, WIKI,
    load_model, retrieval_query,
)
from srs.training.help_func import get_device, get_tokenizer


@dataclass
class Source:
    chunk_id: str      # e.g. "CV_Sergei_Akhmadulin.pdf p.1#1"
    score: float
    text: str


@dataclass
class Reply:
    answer: str
    sources: list[Source] = field(default_factory=list)    # empty when RAG is off


class Thinker:
    def __init__(self, retriever_kind=RETRIEVER, use_rag=USE_RAG, log=print,
                 temperature=TEMPERATURE, rag_temperature=RAG_TEMPERATURE):
        self.log = log                    # where progress messages go (print, or the window)
        self.retriever_kind = retriever_kind
        self.device = get_device()
        self.tokenizer = get_tokenizer()
        self.model = load_model(self.device, self.tokenizer)
        self.temperature = temperature            # RAG off: normal chat, some variety
        self.rag_temperature = rag_temperature    # RAG on: answer spans, repeatable

        self.retrievers = {}              # knowledge base -> retriever, each built once
        self.kb = WIKI                    # "wiki" or the resolved path of a PDF
        self.rag_on = use_rag
        self.history = []                 # [(role, text)], plain questions and answers only
        if self.rag_on:
            self._retriever()

    # ------------------------------------------------------------ knowledge base

    @property
    def kb_name(self) -> str:
        return self.kb if self.kb == WIKI else Path(self.kb).name

    def _retriever(self):
        """The retriever for the current knowledge base, built the first time it is needed."""
        if self.kb not in self.retrievers:
            if self.kb == WIKI:
                from rag.pipeline import build_wiki_retriever
                self.log(f"Building the {self.retriever_kind} retriever over the Wikipedia passages...")
                self.retrievers[self.kb] = build_wiki_retriever(self.tokenizer, kind=self.retriever_kind)
            else:
                from rag.pipeline import build_pdf_retriever
                self.log(f"Building the {self.retriever_kind} retriever over {self.kb_name}...")
                self.retrievers[self.kb] = build_pdf_retriever([self.kb], self.tokenizer,
                                                               kind=self.retriever_kind)
        return self.retrievers[self.kb]

    def _switch_to(self, new_kb):
        """Make new_kb current, turn RAG on and clear the history.

        The history is cleared because retrieval_query adds the previous question, and a
        question about the other knowledge base would pull in wrong chunks.
        If building the retriever fails, the old knowledge base stays and the error is raised.
        """
        old = self.kb
        self.kb = new_kb
        try:
            self._retriever()
        except Exception:
            self.kb = old
            raise
        self.rag_on = True
        self.history.clear()

    def load_pdf(self, path) -> str:
        """Answer from this PDF from now on. Returns its file name.

        Raises FileNotFoundError, rag.pdf_loader.NoTextLayerError (scanned PDF) or
        ValueError (no text) and keeps the old knowledge base in that case.
        """
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"No such file: {path}")
        self._switch_to(str(path.resolve()))
        return self.kb_name

    def use_wiki(self):
        self._switch_to(WIKI)

    def set_rag(self, on: bool):
        self.rag_on = on
        if on:
            self._retriever()

    def clear(self):
        self.history.clear()

    # ------------------------------------------------------------ answering

    def ask(self, question: str) -> Reply:
        question = question.strip()
        if self.rag_on:
            results = self._retriever().search(retrieval_query(question, self.history), k=TOP_K_CHUNKS)
            scores = {chunk.chunk_id: score for chunk, score in results}
            prompt, used = build_rag_prompt(question, [chunk for chunk, _ in results], self.tokenizer,
                                            history=self.history[-RAG_HISTORY:] if RAG_HISTORY else [],
                                            context_budget=CONTEXT_BUDGET)
            answer = self._generate(prompt, RAG_MAX_NEW_TOKENS, self.rag_temperature)
            sources = [Source(c.chunk_id, scores[c.chunk_id], c.text) for c in used]
        else:
            # the history is formatted with the same ChatML template as the training data
            answer = self._generate(self.history + [("user", question)], MAX_NEW_TOKENS,
                                    self.temperature)
            sources = []

        # only the plain question and answer go into the history, never the passages:
        # the context is retrieved again for every question
        self.history.append(("user", question))
        self.history.append(("assistant", answer))
        return Reply(answer, sources)

    def _generate(self, prompt_or_history, max_new_tokens, temperature):
        return generate(self.model, self.tokenizer, self.device, prompt_or_history,
                        max_new_tokens=max_new_tokens, temperature=temperature,
                        top_k=TOP_K, top_p=TOP_P, repetition_penalty=REPETITION_PENALTY)
