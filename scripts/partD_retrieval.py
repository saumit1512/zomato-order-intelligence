"""Part D task 3 - four retrievers compared on the 16 golden questions.
Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval.py
"""
import json
import re

import pandas as pd

from app import config
from app.retrieval import get_system, tokenize
from src.features import md_table
from src.reporting import write_fragment

sysm = get_system()
golden = config.read_json(config.GOLDEN_PATH)
assert len(golden) == 16
NAMES = {"dense": "(a) dense", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF k=60", "rerank": "(d) hybrid + cross-encoder"}
STRATS = list(NAMES)

ranks = {s: [] for s in STRATS}
for g in golden:
    for s in STRATS:
        ids = [d for d, _ in sysm.retrieve(g["question"], s, 10)]
        ranks[s].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)

def hit3(rs): return sum(r is not None and r <= 3 for r in rs) / len(rs)
def mrr(rs): return sum(1 / r if r else 0.0 for r in rs) / len(rs)
table = pd.DataFrame({"#": range(1, 17), "question": [g["question"] for g in golden], "expected": [g["expected_doc_id"] for g in golden],
                      **{NAMES[s]: [r if r else "miss" for r in ranks[s]] for s in STRATS}})
metrics = pd.DataFrame({"retriever": [NAMES[s] for s in STRATS], "Hit Rate@3": [hit3(ranks[s]) for s in STRATS], "MRR": [mrr(ranks[s]) for s in STRATS]})
print(metrics.to_string(index=False))

# best retriever: highest MRR, then Hit@3, then the listed order
best = max(STRATS, key=lambda s: (round(mrr(ranks[s]), 12), hit3(ranks[s]), -STRATS.index(s)))
json.dump({"strategy": best, "mrr": mrr(ranks[best]), "hit_rate_at_3": hit3(ranks[best])}, open(config.BEST_RETRIEVER_PATH, "w"), indent=1)
print("Best retriever (highest MRR):", best)

# ---------------- failure analyses (automatic wording; read and refine in your own words)
STOP = set("a an the i my me we you your is are was were to of for do does can could and or in on at it be this that what which how when where with from by as if not no there have has had get got any".split())
def stems(s): return {w[:5] for w in tokenize(s) if w not in STOP and len(w) > 1}
ident = re.compile(r"zpol-[a-z]{2}-\d{2}|zf-\d+", re.I)
def failing(i): return [s for s in STRATS if ranks[s][i] is None or ranks[s][i] > 3]
order = sorted(range(16), key=lambda i: (-len(failing(i)), i))
chosen = [i for i in order if failing(i)][:4]
if len(chosen) < 2:
    worst = sorted(range(16), key=lambda i: (min(r if r else 99 for r in (ranks[s][i] for s in STRATS)), i), reverse=True)
    chosen = (chosen + [i for i in worst if i not in chosen])[:2]
fa = []
for i in chosen:
    g = golden[i]
    doc_text = sysm.corpus[sysm.ids.index(g["expected_doc_id"])]
    shared = sorted(stems(g["question"]) & stems(doc_text))
    has_id = bool(ident.search(g["question"]))
    rk = {NAMES[s]: (ranks[s][i] if ranks[s][i] else "miss") for s in STRATS}
    fixed = [NAMES[s] for s in STRATS if ranks[s][i] and ranks[s][i] <= 3]
    if has_id and shared:
        cause = "**missing exact term in the embedding view**: the question quotes an identifier or form code that only keyword matching on the indexed `<doc_id>: <text>` string can find"
    elif not shared:
        cause = "**vocabulary mismatch**: the question and the policy share no content word (word stems compared), so keyword matching has nothing to hit and only a meaning-based retriever can bridge the wording"
    else:
        cause = f"**partial lexical overlap only** (shared stems: {', '.join(shared)}): the matching words are common to several policies, so the right document is outranked by neighbours"
    fa.append(f"- **Q{i + 1}** \"{g['question']}\" (expected {g['expected_doc_id']}); ranks {rk}. Cause: {cause}. "
              + (f"Fixed by: {', '.join(fixed)}." if fixed else
                 "**No retriever fixes it.** What would fix it: a query-rewrite step (rephrase the question with policy vocabulary) or an alias list mapping customer wording such as the question's key terms to the policy terms."))

lines = ["## 3. Retrieval strategies and measurement", "",
         f"Embedding path: **{sysm.embedder.kind}**; cross-encoder: **{sysm.cross_kind}**. "
         "Retrievers over the 16 golden questions: (a) dense cosine similarity via the Chroma collection; (b) BM25 (k1 = 1.5, b = 0.75, Lucene-style idf) over tokens from `re.findall(r\"[a-z0-9]+\", text.lower())`, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`, "
         "returning only documents with a positive score; (c) hybrid = reciprocal rank fusion of the top 10 of each with k = 60, score = 1/(60 + dense rank) + 1/(60 + BM25 rank); (d) the hybrid top 10 re-ordered by a cross-encoder. "
         "The table shows the rank of `expected_doc_id` in the top 10 (\"miss\" if absent).", "", md_table(table), "",
         "Hit Rate@3 and Mean Reciprocal Rank (1/rank, 0 for a miss) computed from that table:", "", md_table(metrics, "{:.4f}"), "",
         f"Best retriever by MRR (ties: Hit Rate@3, then listed order): **{NAMES[best]}**; it is the retriever used by `answer()` (saved to `{config.BEST_RETRIEVER_PATH}`).", ""]
if sysm.cross is None:
    lines += ["Row (d) is identical to row (c) because no cross-encoder could be downloaded or run on this machine (allowed by the brief; every other criterion is unaffected).", ""]
lines += ["### Failure analyses (wording generated from the data; refine in your own words)", ""] + fa + [""]
write_fragment("03_retrieval", "\n".join(lines))
print("Wrote fragment 03_retrieval")
