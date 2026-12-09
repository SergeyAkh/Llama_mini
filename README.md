# Llama_mini: a small Llama chat assistant built by hand

A learning project: the Llama architecture written from scratch in PyTorch (grouped-query attention,
RoPE, RMSNorm, SwiGLU), initialised with the pretrained weights of
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and fine-tuned into a small chat
assistant on instruction and conversation data. LoRA and DoRA adapters are implemented by hand as well.

On top of the chat model there is a RAG layer, also written by hand: the assistant can answer from
Wikipedia passages or from a PDF you open, in the terminal or in a small chat window.

The project started as a GPT-2 rebuild (`Mini_assistant_gpt2`); see
[Previous version: GPT-2](#previous-version-gpt-2) for what was learned there.

## What is in here

| Path | Contents |
|---|---|
| `model/Llama_manual_architecture.py` | the Llama architecture: GQA, RoPE, RMSNorm, SwiGLU feed-forward, KV cache |
| `model/Load_llama.py` | downloads the SmolLM2-135M safetensors from Hugging Face and maps them onto the model |
| `model/Llama_full_model.py` | model setup: adapters on the attention and MLP projections, token embeddings |
| `model/LoRA.py`, `model/DoRA.py` | LoRA and DoRA adapters |
| `dataset/chat_format.py` | the chat template and loss masking, shared by data, training and inference |
| `dataset/get_prep_data.py` | builds the chat dataset from Alpaca (cleaned) and OpenAssistant (OASST1) |
| `dataset/New_dataloader.py`, `dataset/batching.py` | tokenisation, labels, length-bucketed batches |
| `dataset/get_rag_data.py` | training data for answering from passages (SQuAD v2) |
| `srs/LLM/config.py` | paths and the model configuration |
| `srs/training/new_training.py` | training loop, `TASK = "chat"` or `"rag"` (settings at the top of the file) |
| `srs/inference/inference.py` | generation and RAG settings, model loading, terminal chat |
| `srs/inference/thinker.py` | `Thinker`: the assistant without UI, used by the terminal chat and the window |
| `srs/inference/gui.py` | chat window (tkinter) with Open PDF, Wikipedia, Clear chat, Exit |
| `srs/inference/help.py` | sampling: temperature, top-k, top-p, repetition penalty, KV cache |
| `rag/` | chunking, BM25, dense and hybrid retrieval, PDF loading, evaluations (see below) |
| `tests/` | unit tests: chat format, model, data pipeline, RAG components, PDF cleaning |
| `Thinker.command` | double-click in Finder (macOS) to open the chat window |

## Model

SmolLM2-135M, rebuilt layer by layer and loaded from the original weights:

| vocabulary | layers | embedding | hidden (MLP) | heads / KV groups | RoPE base | context |
|---|---|---|---|---|---|---|
| 49,152 | 30 | 576 | 1,536 | 9 / 3 | 100,000 | 8,192 (fine-tuned at 512) |

Input and output embeddings are tied.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On first use the SmolLM2 weights, the tokenizer, the datasets and the MiniLM embedding model are
downloaded automatically (they are not stored in this repository).

## Usage

Run everything from the repository root.

```bash
python -m pytest tests                    # unit tests
python -m srs.training.new_training       # fine-tune (TASK, adapter, max length, batch size ... at the top)
python -m srs.inference.inference         # terminal chat with the best checkpoint
python -m srs.inference.gui               # chat window (or double-click Thinker.command)
```

Terminal chat commands: `pdf <path>` answers from a PDF, `wiki` switches back to Wikipedia,
`rag` switches retrieval on/off, `clear` clears the history, `exit` quits.

Answers from passages (RAG on) use greedy decoding (`RAG_TEMPERATURE = 0`), so the same question
gives the same answer; normal chat uses `TEMPERATURE = 0.7`. Both are set in `srs/inference/inference.py`.

## Chat format

ChatML, as used by SmolLM2. Every reply is closed by `<|im_end|>`, so the model learns where a turn
ends. Only assistant text is trained on.

```
<|im_start|>system
{optional system message, e.g. the retrieved passages}<|im_end|>
<|im_start|>user
{user message}<|im_end|>
<|im_start|>assistant
{assistant reply}<|im_end|>
```

## Data

- Alpaca (cleaned): about 46.6k single-turn instructions.
- OASST1: English only, reviewed messages, the two best-ranked replies per prompt, conversations without
  repeated openings, split into train and validation per conversation tree.
- Result: 56,215 training and 6,231 validation conversations, about 11% of the training rows multi-turn.

## RAG layer: answering from Wikipedia passages

The assistant can look up passages before it answers. Everything is in `rag/`, written by hand
(no RAG framework, no vector database).

| Path | Contents |
|---|---|
| `rag/chunking.py` | splits documents into chunks of at most 128 model tokens: paragraphs, then lines, sentences, token windows; headings and table headers stay with their content; overlap of whole lines |
| `rag/wiki_corpus.py` | the knowledge base: `rag-datasets/rag-mini-wikipedia` (3,200 passages, 918 test questions) |
| `rag/bm25.py` | keyword search (BM25, k1 = 1.5, b = 0.75) |
| `rag/dense.py` | embedding search: `all-MiniLM-L6-v2` with mean pooling, cosine similarity, embeddings cached on disk |
| `rag/hybrid.py` | reciprocal rank fusion of BM25 and dense (k = 60) |
| `rag/prompt.py` | puts the best chunks into a system message within a 300-token budget |
| `rag/pipeline.py` | builds the retrievers, shared by the chat and the evaluations |
| `rag/eval_retrieval.py`, `rag/eval_answers.py` | retrieval and answer evaluation |
| `dataset/get_rag_data.py` | training data that teaches the model to answer from passages (SQuAD v2) |

How a question is answered:

1. Retrieve 5 chunks with BM25 + dense search. The previous user message is added to the query,
   so a follow-up like "Did his mother die of pneumonia?" still finds Lincoln.
2. Keep the best chunks that fit into 300 tokens and put them into a system message with the
   instruction to answer only from the context, or to say "I don't know".
3. Generate. The whole prompt stays under the 512 tokens the model was trained on.

```bash
python -m rag.wiki_corpus                                  # download the Wikipedia passages
python -m rag.eval_retrieval --retriever bm25 dense hybrid # retrieval quality
python -m dataset.get_rag_data                             # build the SQuAD training data
python -m srs.training.new_training                        # TASK = "rag": train the RAG model
python -m rag.eval_answers --set both --n 100              # answer quality
python -m srs.inference.inference                          # chat; type 'rag' to switch retrieval on/off
```

### Retrieval

508 test questions with a text answer (the 410 yes/no questions cannot be scored this way). A hit
means the answer text appears in one of the top-k chunks; 382 answers appear in the corpus at all.

| | hit@1 | hit@3 | hit@10 | MRR |
|---|---|---|---|---|
| BM25 | 47.8% | 57.5% | 65.0% | 0.533 |
| dense (MiniLM) | 41.3% | 53.7% | 62.8% | 0.487 |
| hybrid (RRF) | 46.7% | 59.3% | 66.1% | 0.534 |

BM25 is strong here because the questions were written by people reading the passages and reuse
their words and names. Dense search finds paraphrases but blurs names and numbers; the hybrid is
slightly better than both.

### Teaching the model to use the passages

Without extra training the chat model ignored the context: it gave the same answer with and
without passages. So it was fine-tuned once more (LoRA, from the chat checkpoint, 1 epoch,
3 h 20 min on a MacBook CPU) on 16,000 SQuAD v2 examples in exactly the chat's RAG format:

- 75%: the chunk with the answer plus 1-2 distractor chunks in random order -> the answer span
- 25%: unanswerable questions, or the answer chunk removed -> "I don't know."
- plus 8,000 Alpaca / OASST rows so normal chatting is not forgotten

SQuAD validation (200 examples, context always given):

| | chat model | RAG model |
|---|---|---|
| answer in context: correct | 30.0% | 49.3% |
| answer in context: says "I don't know" | 1.3% | 9.3% |
| unanswerable: says "I don't know" | 0% | 60% |
| answer chunk removed: says "I don't know" | 0% | 100% |

Wikipedia test questions (first 100 with a text answer, real retrieval):

| | correct | says "I don't know" |
|---|---|---|
| chat model, no RAG | 4% | 0% |
| chat model + RAG | 21% | 0% |
| RAG model, no RAG | 1% | 48% |
| RAG model + RAG | 26% | 11% |

The RAG model answers from the passages and refuses instead of inventing when they do not help.
Before, "Who assassinated Lincoln?" with unhelpful passages produced a confident wrong answer
(Robert E. Lee); now the model says it does not know. The chat model's 21% with RAG is flattering:
its long replies sometimes contain the answer string by chance, and it never refuses.

### Run 2: varied passage lengths - not kept

Retrained from the chat model with training passages shortened at random to 1-2 / 3-4 sentences
or kept as full chunks, up to 5 passages per prompt (checkpoint `llama_rag_v2`). On all 508
Wikipedia questions with a text answer (answer in the retrieved passages for 299 of them):

| | run 1 (`llama_rag`) | run 2 (`llama_rag_v2`, final weights) |
|---|---|---|
| answer in context: correct (reading) | 45.2% | 42.8% |
| answer in context: says "I don't know" | 7.0% | 5.7% |
| answer not in context: says "I don't know" | 32.5% | 28.2% |
| all: correct | 27.8% | 26.2% |

Short passages were not the bottleneck; run 1 stays the chat model (`MODEL_NAMES` in
`srs/inference/inference.py`). Lessons: compare on all 508 questions (100 gave +-6 points of
noise); the training script's "best" checkpoint compared a 150-batch loss with a full-set loss
(fixed: in TASK = "rag" every evaluation uses the full validation set); `eval_answers --latest`
evaluates a run's final weights.

### PDFs and the chat window

The assistant can also answer from a PDF. The retrieval and the prompt are unchanged; only the
step before chunking and the chat are new.

| Path | Contents |
|---|---|
| `rag/pdf_loader.py` | PDF -> one `(source, text)` document per page with `pypdf`, source = `"<file> p.<n>"`; cleaning: NFKC + soft hyphens, repeated header/footer lines dropped (first/last lines seen on >= 50% of pages, digits ignored), line-end hyphens joined, wrapped lines joined into paragraphs (a paragraph ends at a sentence end + capital, a short line, or before a bullet); scanned PDFs raise `NoTextLayerError` |
| `rag/pipeline.py` | `build_pdf_retriever(paths, tokenizer, kind)`; dense embeddings cached as `pdf_<sha1 of the files>_<model>_<max_tokens>_<overlap>.pt`, so the Wikipedia cache is never overwritten |
| `srs/inference/inference.py` | settings, model loading and the terminal loop over `Thinker`: `pdf <path>` answers from a PDF, `wiki` switches back, switching clears the history |
| `srs/inference/thinker.py` | `Thinker`: the assistant without UI (`ask`, `load_pdf`, `use_wiki`, `set_rag`, `clear`), `ask` returns the answer and its sources |
| `srs/inference/gui.py` | tkinter window: Open PDF…, Wikipedia, Clear chat, knowledge base on/off; the model runs in a background thread |
| `tests/test_pdf_reader.py` | hyphen join, paragraphs, header/footer, bullets |

```bash
python -m rag.pdf_loader file.pdf     # pages -> chunks, prints the first 3
python -m srs.inference.gui           # chat window
```

Test document: a 2-page CV (12 chunks). With questions in the CV's own words the answer chunk
is in the top 3 for BM25, dense and hybrid; "Which company is he an analyst at?" -> "My current company" in the window. Questions in other words ("Where do I work?") miss: the name is
only in the header chunk and "work" never appears, so the header wins. Possible fix: prefix every
chunk with the document title. With only 12 chunks the hybrid RRF scores are nearly all tied.
Two-column layouts and tables are not handled.

### Known limits and next steps

- Overall about 28% = 59% (answer retrieved) x 45% (answer read correctly). Both factors limit it.
- Reading: about 45% looks like the limit of the 135M model; a larger base (e.g. Qwen2.5-0.5B,
  which also supports Russian) or more training are the levers.
- Retrieval: the answer is not in the passages for 41% of questions. No stemming in BM25
  ("assassinated" does not match "assassination"); MiniLM is weaker than BM25 here.
- Questions that need arithmetic ("four score and seven years ago" -> 1776) stay out of reach for a 135M model.
- Some Wikipedia passages contain broken characters from the dataset itself (`Lincolnâs` instead of `Lincoln's`).
- PDFs: only fact questions fit the 300-token context ("summarize the PDF" does not).

## Previous version: GPT-2

The first version rebuilt GPT-2 by hand and loaded OpenAI's original weights. GPT-2 small (124M),
full fine-tune, 3 epochs on a MacBook CPU (about 3.6 hours per epoch), reached a validation loss of
1.985 (perplexity 7.28, assistant tokens only; about 3.4 before fine-tuning). It answered simple
questions ("What is the capital of France?" -> "The capital of France is Paris.") but not arithmetic,
and it kept track of earlier turns poorly. That led to the switch to SmolLM2, a newer model of a
similar size trained on much more data. `model/Load_model.py` (the GPT-2 checkpoint loader, the only
part that needs TensorFlow) is still in the repository.

What I learned from it:

- Truncating conversations at 300 tokens removed the end token from many examples and most later turns.
- Different templates for training data and for chat prompts made a small model behave inconsistently.
- Randomly initialised embeddings for new chat tokens gave them near-zero logits, far above the
  real tokens (initial loss about 96). Initialising them from the mean of the existing embeddings fixed it.
- With adapters, the new token rows were frozen and could never be learned.

## Credits and licences

Built on HuggingFaceTB/SmolLM2-135M (and, in the first version, OpenAI's GPT-2), the
`yahma/alpaca-cleaned` dataset (derived from Stanford Alpaca) and `OpenAssistant/oasst1`. The RAG layer
uses `rag-datasets/rag-mini-wikipedia`, `rajpurkar/squad_v2` and `sentence-transformers/all-MiniLM-L6-v2`;
PDFs are read with `pypdf`. The weights and datasets are not included here; check the licence of each
source before reusing them.
