from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from transformers.utils import logging as hf_logging
from srs.training.help_func import get_device,get_tokenizer

hf_logging.set_verbosity_error()     # hide warnings and load reports, keep real errors
hf_logging.disable_progress_bar()    # hide the "Loading weights 100%" bar

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def _default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

class Encoder:
    def __init__(self, model_name=MODEL_NAME, device=None, batch_size=64):
        self.batch_size = batch_size
        self.model_name = model_name
        if device is None:
            self.device = _default_device()
        else:
            self.device = device
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        self.model.eval()

    def encode(self, texts):
        if not texts:
            return torch.empty(0, self.model.config.hidden_size)
        results = []
        for start in range(0, len(texts), self.batch_size):
            text_batch = texts[start:start + self.batch_size]
            tokenized_text = self.tokenizer(text_batch, padding =True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**tokenized_text)
                last_hidden_state = out.last_hidden_state
                res = mean_pool(last_hidden_state, tokenized_text['attention_mask'])
                res = F.normalize(res, dim=1).cpu()

            results.append(res)
        results = torch.cat(results, dim=0)
        return results

class DenseIndex:
    def __init__(self, chunks, encoder, cache_path=None):
        self.chunks = chunks
        self.encoder = encoder
        self.cache_path = cache_path
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        self.chunk_text = [chunk.text for chunk in chunks]
        cached = self._load_cache()
        if cached is not None:
            self.embeddings = cached
        else:
            self.embeddings = encoder.encode(self.chunk_text)
            self._save_cache()

    def _load_cache(self):
        """The cached embeddings if they belong to these chunks and this model, else None."""
        if self.cache_path is None or not Path(self.cache_path).exists():
            return None
        data = torch.load(self.cache_path, map_location="cpu")
        if data["model"] != self.encoder.model_name or data["chunk_ids"] != self.chunk_ids:
            return None
        return data["embeddings"]
    def _save_cache(self):
        if self.cache_path is None:
            return
        Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.encoder.model_name
                       , "chunk_ids": self.chunk_ids
                       , "embeddings": self.embeddings}, self.cache_path)

    def search(self, query, k=5):
        q = self.encoder.encode([query])[0]
        scores = self.embeddings @ q
        top = torch.topk(scores, min(k, len(scores)))
        return [(self.chunks[i], s)  for s, i in zip(top.values.tolist(), top.indices.tolist())]



