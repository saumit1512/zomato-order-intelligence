"""Part D task 2 - build the retrieval index (rebuilds the persisted Chroma collection with one command).
Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np
import pandas as pd

from app import config
from app.retrieval import RetrievalSystem, category_of
from src.features import md_table
from src.reporting import write_fragment

sysm = RetrievalSystem()
col, vecs = sysm.build_collection()

# --- index assertions
assert vecs.shape == (18, sysm.embedder.dim), vecs.shape
norms = np.linalg.norm(vecs, axis=1)
assert np.all(np.abs(norms - 1.0) < 1e-6), norms
print(f"Embedder: {sysm.embedder.kind}; dimension {sysm.embedder.dim}; every vector has unit length (max deviation {np.abs(norms - 1).max():.2e})")

# --- lengths and chunking (chunk size 300)
len_text = max(len(t) for t in sysm.texts)
len_index = max(len(s) for s in sysm.corpus)
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    split = splitter.split_text
    how = "langchain-text-splitters `RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)`"
except Exception:
    split = lambda s: [s] if len(s) <= 300 else [s[:300], s[300:]]
    how = "a minimal splitter (chunk size 300)"
chunks_text = [len(split(t)) for t in sysm.texts]
chunks_idx = [len(split(s)) for s in sysm.corpus]
assert all(c == 1 for c in chunks_text) and all(c == 1 for c in chunks_idx)
print(f"Longest policy text {len_text} characters; longest indexed string {len_index}; all 18 documents are single chunks at size 300")

# --- collection facts and a metadata-filtered query
count = col.count()
cfg = getattr(col, "configuration", None) or getattr(col, "metadata", None)
q = "refund for my cancelled order"
hits = sysm.dense(q, n=3, where={"category": "RF"})
print("Collection count:", count)
print("Metadata-filtered query (category = RF):", hits)
flt = pd.DataFrame([{"rank": i + 1, "doc_id": d, "category": category_of(d), "cosine similarity (1 - distance)": s} for i, (d, s) in enumerate(hits)])

lines = ["## 2. Retrieval index", "",
         f"Corpus: `data/help_center.json`, 18 policy documents, each indexed as the string `\"<doc_id>: <text>\"` (for example `{sysm.corpus[15]}`) for every retriever and for the threshold guardrail, because customers quote policy identifiers. "
         f"Embedding model: **{sysm.embedder.kind}**, same model for documents and queries, normalised vectors. "
         + ("" if "MiniLM" in sysm.embedder.kind else "(The sentence-embedding model could not be downloaded here, so the TF-IDF stand-in is used and the dense column is labelled accordingly, as the brief allows.) "), "",
         f"Assertions passed: vector matrix shape (18, {sysm.embedder.dim}) and every vector has unit length within 1e-6 (max deviation {np.abs(norms - 1).max():.2e}).", "",
         "### Chunking", "",
         md_table(pd.DataFrame({"measure": ["longest policy text alone (characters)", "longest indexed string \"<doc_id>: <text>\" (characters)", "documents split into more than one chunk at size 300 (text alone / indexed string)"],
                                "value": [len_text, len_index, f"{sum(c > 1 for c in chunks_text)} / {sum(c > 1 for c in chunks_idx)}"]})), "",
         f"A recursive character splitter ({how}) with chunk size 300 leaves all 18 documents as single chunks, both for the text alone (longest {len_text}) and for the indexed string (longest {len_index}). "
         "One document therefore equals one chunk. Splitting would only damage these policies: each is one self-contained rule (an amount, a deadline, a condition), and cutting it would separate a condition from its consequence "
         "and leave fragments that retrieve badly and answer nothing on their own.", "",
         "### Chroma collection", "",
         f"Persisted ChromaDB collection `{config.COLLECTION_NAME}` in `{config.CHROMA_PATH}/` created with cosine distance (`configuration={{\"hnsw\": {{\"space\": \"cosine\"}}}}`; Chroma's default is squared Euclidean), "
         "metadata `{\"category\": <two letters after ZPOL->}`. Similarity is `1 - distance` for the cosine collection. The folder is in `.gitignore`; `python scripts/partD_build_index.py` rebuilds it.", "",
         f"**Collection count: {count}**", "",
         f"Metadata-filtered query (`where={{\"category\": \"RF\"}}`, query \"{q}\", refund policies only):", "", md_table(flt, "{:.4f}"), ""]
write_fragment("02_index", "\n".join(lines))
print("Wrote fragment 02_index")
