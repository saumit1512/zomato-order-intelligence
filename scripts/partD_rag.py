"""Part D task 4 - grounded answers and the similarity-threshold guardrail (threshold sweep).
Run from the repository root (after partD_build_index.py and partD_retrieval.py):  PYTHONPATH=. python scripts/partD_rag.py
"""
import json

import pandas as pd

from app import config, llm
from app.rag import answer, top_similarity
from app.retrieval import get_system
from src.features import md_table
from src.reporting import write_fragment

get_system()
golden = config.read_json(config.GOLDEN_PATH)
oos = config.read_json(config.OOS_PATH)
kinds = pd.Series([o["type"] for o in oos]).value_counts().to_dict()
assert len(oos) == 8 and kinds.get("near-domain", 0) >= 3 and kinds.get("far-domain", 0) >= 3
g_sim = [top_similarity(g["question"]) for g in golden]
o_sim = [top_similarity(o["question"]) for o in oos]

rows = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered = sum(s >= t for s in g_sim)
    refused = sum(s < t for s in o_sim)
    rows.append({"threshold": t, "golden answered": answered / 16, "out-of-scope refused": refused / 8, "combined correct behaviour": (answered + refused) / 24})
sweep = pd.DataFrame(rows)
best_row = sweep.loc[sweep["combined correct behaviour"].round(12).idxmax()]       # idxmax keeps the first (lowest) threshold on ties
chosen = float(best_row["threshold"])
json.dump({"threshold": chosen, "combined_correct_behaviour": float(best_row["combined correct behaviour"]),
           "rule": "highest combined rate on the 16 golden + 8 out-of-scope questions; ties -> lower threshold"},
          open(config.THRESHOLD_PATH, "w"), indent=1)
print(sweep.round(4).to_string(index=False)); print("Chosen threshold:", chosen)

oos_tbl = pd.DataFrame({"question": [o["question"] for o in oos], "type": [o["type"] for o in oos], "top dense similarity": o_sim})
# demonstration with the chosen threshold
demo_q = [golden[3]["question"], golden[8]["question"], oos[0]["question"], oos[4]["question"]]
demo = []
for q in demo_q:
    r = answer(q, threshold=chosen)
    demo.append({"question": q, "top similarity": r["top_similarity"], "outcome": "refused (no generation)" if r["refused"] else "answered", "answer": r["answer"]})
    assert (not r["refused"]) or r["answer"] == config.REFUSAL
lines = ["## 4. Grounded answers and the similarity-threshold guardrail", "",
         f"Model path for generation: **{llm.describe()}**. `prompts/rag_answer.txt` contains a policy-assistant role, the instruction \"Answer only using the context below. If the answer is not in the context, say you do not know\", the retrieved context and the question. "
         f"`answer(question)` retrieves the top 3 documents with the best retriever of task 3 (**{json.load(open(config.BEST_RETRIEVER_PATH))['strategy']}**) and generates"
         + (" with the local model." if llm.mode() == "qwen" else " with the stub, which returns the top retrieved policy text verbatim."), "",
         f"Guardrail: if the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below the threshold, `answer()` returns exactly `{config.REFUSAL}` without generating. "
         f"`data/oos_questions.json` holds 8 out-of-scope questions of my own ({kinds.get('near-domain', 0)} near-domain with food-delivery vocabulary, {kinds.get('far-domain', 0)} far-domain):", "",
         md_table(oos_tbl, "{:.3f}"), "",
         "Threshold sweep (golden answered = share of the 16 golden questions whose top similarity reaches the threshold; out-of-scope refused = share of the 8 questions below it; combined = (golden answered + out-of-scope refused) / 24):", "",
         md_table(sweep, "{:.4f}"), "",
         f"Chosen threshold: **{chosen:.2f}** (highest combined rate {best_row['combined correct behaviour']:.4f}; ties go to the lower threshold; saved to `{config.THRESHOLD_PATH}`).", "",
         "Why the threshold matters in both directions: a threshold that is too **high** refuses legitimate customers whose wording differs from the policy text (lost answers, more tickets for human agents); "
         "a threshold that is too **low** lets unrelated or unanswerable questions through, and the model then generates an answer from the nearest but irrelevant policy, which is a confident wrong answer.", "",
         "Examples with the chosen threshold:", "", md_table(pd.DataFrame(demo), "{:.3f}"), ""]
write_fragment("04_rag_threshold", "\n".join(lines))
print("Wrote fragment 04_rag_threshold")
