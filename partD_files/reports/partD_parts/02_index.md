## 2. Retrieval index

Corpus: `data/help_center.json`, 18 policy documents, each indexed as the string `"<doc_id>: <text>"` (for example `ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.`) for every retriever and for the threshold guardrail, because customers quote policy identifiers. Embedding model: **TF-IDF stand-in (cosine on TF-IDF vectors)**, same model for documents and queries, normalised vectors. (The sentence-embedding model could not be downloaded here, so the TF-IDF stand-in is used and the dense column is labelled accordingly, as the brief allows.) 

Assertions passed: vector matrix shape (18, 201) and every vector has unit length within 1e-6 (max deviation 2.22e-16).

### Chunking

| measure | value |
|---|---|
| longest policy text alone (characters) | 130 |
| longest indexed string "<doc_id>: <text>" (characters) | 142 |
| documents split into more than one chunk at size 300 (text alone / indexed string) | 0 / 0 |

A recursive character splitter (langchain-text-splitters `RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)`) with chunk size 300 leaves all 18 documents as single chunks, both for the text alone (longest 130) and for the indexed string (longest 142). One document therefore equals one chunk. Splitting would only damage these policies: each is one self-contained rule (an amount, a deadline, a condition), and cutting it would separate a condition from its consequence and leave fragments that retrieve badly and answer nothing on their own.

### Chroma collection

Persisted ChromaDB collection `help_center` in `chroma_store/` created with cosine distance (`configuration={"hnsw": {"space": "cosine"}}`; Chroma's default is squared Euclidean), metadata `{"category": <two letters after ZPOL->}`. Similarity is `1 - distance` for the cosine collection. The folder is in `.gitignore`; `python scripts/partD_build_index.py` rebuilds it.

**Collection count: 18**

Metadata-filtered query (`where={"category": "RF"}`, query "refund for my cancelled order", refund policies only):

| rank | doc_id | category | cosine similarity (1 - distance) |
|---|---|---|---|
| 1 | ZPOL-RF-03 | RF | 0.3452 |
| 2 | ZPOL-RF-02 | RF | 0.1845 |
| 3 | ZPOL-RF-01 | RF | 0.0600 |
