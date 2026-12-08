"""Retrieval for the support assistant: dense (Chroma, cosine), BM25, hybrid (RRF) and cross-encoder re-ranking.

Every document is indexed as the string "<doc_id>: <text>" so that identifiers customers quote are searchable.
Embeddings: all-MiniLM-L6-v2 (normalised) when it can be downloaded, otherwise a TF-IDF stand-in (labelled in the report).
"""
import math
import re

import numpy as np

from app import config

_TOKEN = re.compile(r"[a-z0-9]+")
_SYSTEM = None


def tokenize(text):
    """Split on anything other than letters and digits: ZPOL-GC-04 -> zpol, gc, 04."""
    return _TOKEN.findall(text.lower())


def load_docs():
    docs = config.read_json(config.HELP_CENTER_PATH)
    ids = [d["doc_id"] for d in docs]
    texts = [d["text"] for d in docs]
    return ids, texts, [f"{i}: {t}" for i, t in zip(ids, texts)]


def category_of(doc_id):
    return doc_id.split("-")[1]                    # ZPOL-RF-01 -> RF


class Embedder:
    """Same model for documents and queries; vectors are L2-normalised."""
    def __init__(self, corpus):
        self.kind, self.dim = None, None
        if not config.force_stub():
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(config.EMBED_MODEL)
                self.kind = "all-MiniLM-L6-v2"
                self.dim = int(self.model.get_sentence_embedding_dimension())
            except Exception:
                self.kind = None
        if self.kind is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", sublinear_tf=True).fit(corpus)
            self.kind = "TF-IDF stand-in (cosine on TF-IDF vectors)"
            self.dim = len(self.vec.vocabulary_)
            self.model = None

    def encode(self, strings):
        if self.model is not None:
            return np.asarray(self.model.encode(list(strings), normalize_embeddings=True), dtype=float)
        return self.vec.transform(list(strings)).toarray().astype(float)       # l2-normalised by default


class RetrievalSystem:
    def __init__(self):
        self.ids, self.texts, self.corpus = load_docs()
        self.embedder = Embedder(self.corpus)
        self._collection = None
        # BM25 statistics (Lucene-style idf, always positive)
        self.k1, self.b = 1.5, 0.75
        self.tok = [tokenize(s) for s in self.corpus]
        self.dl = np.array([len(t) for t in self.tok], dtype=float)
        self.avgdl = self.dl.mean()
        df = {}
        for t in self.tok:
            for w in set(t):
                df[w] = df.get(w, 0) + 1
        n = len(self.tok)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.cross = None
        self.cross_kind = "not available (row (d) reported identical to row (c))"
        if not config.force_stub():
            try:
                from sentence_transformers import CrossEncoder
                self.cross = CrossEncoder(config.CROSS_ENCODER_MODEL)
                self.cross_kind = config.CROSS_ENCODER_MODEL
            except Exception:
                self.cross = None

    # ---------------- Chroma collection
    def build_collection(self):
        import chromadb
        client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
        try:                                                          # cosine distance, not Chroma's default squared L2
            col = client.create_collection(config.COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})
        except Exception:
            col = client.create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        vecs = self.embedder.encode(self.corpus)
        col.add(ids=self.ids, embeddings=vecs.tolist(), documents=self.corpus,
                metadatas=[{"category": category_of(i)} for i in self.ids])
        self._collection = col
        return col, vecs

    def collection(self):
        if self._collection is None:
            import chromadb
            client = chromadb.PersistentClient(path=config.CHROMA_PATH)
            try:
                self._collection = client.get_collection(config.COLLECTION_NAME)
            except Exception:
                self._collection, _ = self.build_collection()
        return self._collection

    # ---------------- retrievers
    def dense(self, query, n=10, where=None):
        """[(doc_id, cosine similarity)] ; similarity = 1 - distance for the cosine collection."""
        q = self.embedder.encode([query])[0]
        if np.linalg.norm(q) < 1e-12:                                 # no overlap with the vocabulary at all
            return []
        kw = {"where": where} if where else {}
        res = self.collection().query(query_embeddings=[q.tolist()], n_results=min(n, len(self.ids)), **kw)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def bm25(self, query, n=10):
        q = set(tokenize(query))
        scores = np.zeros(len(self.tok))
        for j, toks in enumerate(self.tok):
            tf = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            for w in q:
                if w in tf:
                    f = tf[w]
                    scores[j] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[j] / self.avgdl))
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], self.ids[j]))
        return [(self.ids[j], float(scores[j])) for j in order if scores[j] > 0][:n]     # positive scores only

    def hybrid(self, query, n=10, k=config.RRF_K):
        """Reciprocal rank fusion of the dense and BM25 top 10: 1/(k + rank_dense) + 1/(k + rank_bm25)."""
        d = {doc: r for r, (doc, _) in enumerate(self.dense(query, 10), start=1)}
        b = {doc: r for r, (doc, _) in enumerate(self.bm25(query, 10), start=1)}
        score = {doc: (1 / (k + d[doc]) if doc in d else 0.0) + (1 / (k + b[doc]) if doc in b else 0.0) for doc in set(d) | set(b)}
        order = sorted(score, key=lambda doc: (-score[doc], d.get(doc, 10 ** 6), doc))
        return [(doc, score[doc]) for doc in order][:n]

    def rerank(self, query, n=10):
        """Hybrid top 10 re-ordered by a cross-encoder (identical to hybrid when no cross-encoder is available)."""
        cand = self.hybrid(query, 10)
        if self.cross is None or not cand:
            return cand[:n]
        text = dict(zip(self.ids, self.corpus))
        sc = self.cross.predict([(query, text[doc]) for doc, _ in cand])
        order = sorted(range(len(cand)), key=lambda j: (-float(sc[j]), cand[j][0]))
        return [(cand[j][0], float(sc[j])) for j in order][:n]

    def retrieve(self, query, strategy="hybrid", n=10):
        return {"dense": self.dense, "bm25": self.bm25, "hybrid": self.hybrid, "rerank": self.rerank}[strategy](query, n)


def get_system():
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = RetrievalSystem()
    return _SYSTEM
