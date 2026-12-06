

class HybridIndex:
    def __init__(self, retrievers, k_rrf=60, depth=50):
        self.retrievers = retrievers
        self.k_rrf = k_rrf
        self.depth = depth
    def search(self, query, k=5):
        score = {}
        chunks = {}
        for retriever in self.retrievers:
            results = retriever.search(query, k=self.depth)
            for rank, (chunk,_) in enumerate(results, start=1):
                cid = chunk.chunk_id
                score[cid] = score.get(cid, 0.0) + 1/(self.k_rrf + rank)
                chunks[cid] = chunk

        order = sorted(score, key=lambda cid: score[cid], reverse=True)  # ids, best first
        return [(chunks[cid], score[cid]) for cid in order[:k]]