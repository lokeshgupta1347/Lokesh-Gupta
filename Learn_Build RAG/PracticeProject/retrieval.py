# retrieval.py
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


class HybridRetriever:
    """Vector search + BM25 keyword search, merged with RRF, then reranked."""

    def __init__(self, collection):
        self.collection = collection

        data = collection.get()                  # all chunks in the DB
        self.ids = data["ids"]
        self.docs = data["documents"]
        self.metas = data["metadatas"]
        self.by_id = {i: n for n, i in enumerate(self.ids)}

        self.bm25 = BM25Okapi([self._tok(d) for d in self.docs])
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    @staticmethod
    def _tok(text):
        return re.findall(r"\w+", text.lower())

    def _vector(self, q, k):
        res = self.collection.query(query_texts=[q], n_results=k)
        return res["ids"][0], dict(zip(res["ids"][0], res["distances"][0]))

    def _keyword(self, q, k):
        scores = self.bm25.get_scores(self._tok(q))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in top if scores[i] > 0]

    @staticmethod
    def _rrf(lists, c=60):
        scores = {}
        for ids in lists:
            for rank, id_ in enumerate(ids):
                scores[id_] = scores.get(id_, 0) + 1 / (c + rank + 1)
        return sorted(scores, key=scores.get, reverse=True)

    def retrieve(self, question, candidates=20, top_n=4):
        """Returns (top_n chunks, best vector distance)."""
        vec_ids, vec_dist = self._vector(question, candidates)
        kw_ids = self._keyword(question, candidates)
        merged = self._rrf([vec_ids, kw_ids])[:candidates]

        chunks = []
        for id_ in merged:
            n = self.by_id[id_]
            chunks.append({
                "id": id_,
                "text": self.docs[n],
                "source": self.metas[n]["source"],
                "page": self.metas[n]["page"],
                "distance": vec_dist.get(id_, 1.0),   # 1.0 = vector search didn't find it
            })

        if not chunks:
            return [], 1.0

        scores = self.reranker.predict([(question, c["text"]) for c in chunks])
        for c, s in zip(chunks, scores):
            c["rerank_score"] = float(s)
        chunks.sort(key=lambda c: c["rerank_score"], reverse=True)

        best_distance = min(vec_dist.values()) if vec_dist else 1.0
        return chunks[:top_n], best_distance