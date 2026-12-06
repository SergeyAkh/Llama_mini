# Mini_assistant_gpt2: a GPT-2 chat assistant built by hand

A learning project: GPT-2 written from scratch in PyTorch, initialised with OpenAI's original
pretrained weights and fine-tuned into a small chat assistant on instruction and conversation data.
LoRA and DoRA adapters are implemented as well; the best run so far is a full fine-tune of GPT-2 small (124M).

## What is in here

| Path | Contents |
|---|---|
| `model/GPT_manual_architecture.py` | the GPT-2 architecture (attention, blocks, layer norm) |
| `model/Load_model.py` | downloads the OpenAI checkpoint and loads it into the model |
| `model/LoRA.py`, `model/DoRA.py`, `model/GPT_full_model.py` | adapters, token-embedding resizing, model setup |
| `dataset/chat_format.py` | the chat template and loss masking, shared by data, training and inference |
| `dataset/get_prep_data.py` | builds the dataset from Alpaca (cleaned) and OpenAssistant (OASST1) |
| `dataset/New_dataloader.py`, `dataset/batching.py` | tokenisation, labels, length-bucketed batches |
| `srs/training/new_training.py` | training loop (settings are at the top of the file) |
| `srs/inference/` | generation (temperature, top-k, top-p) and a small chat loop |
| `tests/test_pipeline.py` | unit tests for the template, masking, truncation and batching |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

TensorFlow is only needed to read the original OpenAI checkpoint. On first use the GPT-2 weights,
the tokenizer and the two datasets are downloaded automatically (they are not stored in this repository).

## Usage

Run everything from the repository root.

```bash
python tests/test_pipeline.py            # quick checks, no GPU needed
python -m srs.training.new_training      # fine-tune (adapter, max length, batch size, DEVICE ... are set at the top)
python -m srs.inference.inference        # chat with the best checkpoint
```

## Chat format

Every reply is closed by `<|endoftext|>`, so the model learns where a turn ends. Only assistant text is trained on.

```
<|user|>
{user message}
<|assistant|>
{assistant reply}<|endoftext|><|user|>
{next user message}
<|assistant|>
...
```

## Data

- Alpaca (cleaned): about 46.6k single-turn instructions.
- OASST1: English only, reviewed messages, the two best-ranked replies per prompt, conversations without
  repeated openings, split into train and validation per conversation tree.
- Result: 56,215 training and 6,231 validation conversations, about 11% of the training rows multi-turn.

## Results

GPT-2 small (124M), full fine-tune, 3 epochs, trained on a MacBook CPU (about 3.6 hours per epoch).

| | validation loss | perplexity |
|---|---|---|
| before fine-tuning (small sample) | about 3.4 | about 31 |
| after 3 epochs | 1.985 | 7.28 |

Loss and perplexity are measured on assistant tokens only.

Example (greedy decoding):

- "What is the capital of France?" -> "The capital of France is Paris."
- "Convert 10 cm to meters." -> wrong number. A 124M model does not do arithmetic.
- Multi-turn: it picks up the name from an earlier turn but often does not answer the question asked.

## Limitations

GPT-2 small is a weak base for conversation: it follows simple instructions and stops properly, but
arithmetic and keeping track of earlier turns are unreliable. The multi-turn share of the data is small.
Larger GPT-2 sizes and more conversation data are the next things to try.

## What I learned from the first version

- Truncating conversations at 300 tokens removed the end token from many examples and most later turns.
- Different templates for training data and for chat prompts made a small model behave inconsistently.
- Randomly initialised embeddings for the two new chat tokens gave them near-zero logits, far above the
  real tokens (initial loss about 96). Initialising them from the mean of the existing embeddings fixed it.
- With adapters, the new token rows were frozen and could never be learned.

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

### Known limits and next steps

- Training passages were always full 128-token chunks, while many Wikipedia passages are a single
  sentence; on very short passages the model tends to say "I don't know". Varying the passage
  length in the training data is the next fix.
- The scores do not yet separate retrieval misses from reading misses.
- No stemming in BM25 ("assassinated" does not match "assassination").
- Questions that need arithmetic ("four score and seven years ago" -> 1776) stay out of reach for a 135M model.
- Some Wikipedia passages contain broken characters from the dataset itself (`Lincolnâs` instead of `Lincoln's`).

## Credits and licences

Built on OpenAI's GPT-2 and HuggingFaceTB/SmolLM2-135M, the `yahma/alpaca-cleaned` dataset (derived
from Stanford Alpaca) and `OpenAssistant/oasst1`. The RAG layer uses `rag-datasets/rag-mini-wikipedia`,
`rajpurkar/squad_v2` and `sentence-transformers/all-MiniLM-L6-v2`. The weights and datasets are not included here; check the licence of each
source before reusing them.
# Llama_mini
