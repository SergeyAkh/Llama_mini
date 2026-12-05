import re
import math
from collections import Counter

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
}

WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase words and numbers, punctuation and stop words removed."""
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOP_WORDS]


print()

class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = chunks
        self.N = len(chunks)

        self.tfs = [Counter(tokenize(c.text)) for c in chunks]

        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lengths) / self.N if self.N else 0.0

        # document frequency: in how many chunks each word appears (once per chunk)
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())

        # inverse document frequency: rare words get a high weight, common words a low one
        self.idf = {w: math.log((self.N - n + 0.5) / (n + 0.5) + 1) for w, n in df.items()}

    def search(self, query, k=5):
        q_words = tokenize(query)
        results = []
        for chunk, tf, length in zip(self.corpus, self.tfs, self.lengths):
            score = 0.0
            for w in q_words:
                f = tf[w]
                if f == 0:
                    continue
                norm = self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                results.append((chunk, score))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results[:k]
