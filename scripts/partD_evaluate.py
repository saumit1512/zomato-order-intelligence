"""Part D task 6 - evaluation of the assistant: judge scores, component-wise failure table, human-vs-judge comparison.
Run from the repository root (after the other partD scripts):  PYTHONPATH=. python scripts/partD_evaluate.py
Before the final run, fill data/human_grades.json (your own accuracy grades 1-5 for the 8 listed answers) and rerun.
"""
import json
import os

import numpy as np
import pandas as pd

from app import config, llm
from app.judge import DIMS, judge
from app.rag import best_strategy, load_threshold, reply
from app.retrieval import get_system
from src.features import md_table
from src.reporting import write_fragment

sysm = get_system()
golden = config.read_json(config.GOLDEN_PATH)
strategy, thr = best_strategy(), load_threshold()
text_of = dict(zip(sysm.ids, sysm.texts))
rows, scores, fallbacks = [], [], 0
for i, g in enumerate(golden):
    r = reply(g["question"])
    retrieved = [d for d, _ in sysm.retrieve(g["question"], strategy, 3)]
    ctx = "\n".join(text_of[d] for d in r["retrieved"]) if r["retrieved"] else ""
    sc, fb = judge(g["question"], r["reply"], ctx, text_of[g["expected_doc_id"]])
    fallbacks += int(fb)
    scores.append(sc)
    rows.append({"#": i + 1, "question": g["question"], "retrieval hit@3": "yes" if g["expected_doc_id"] in retrieved else "no",
                 "threshold guardrail": "answered" if r["status"] == "answered" else ("refused" if r["status"] == "refused_threshold" else r["status"]),
                 "judge accuracy": sc["accuracy"]["score"], "answer": r["reply"]})
comp = pd.DataFrame(rows)
means = pd.DataFrame({"dimension": DIMS, "mean score (1-5)": [np.mean([s[d]["score"] for s in scores]) for d in DIMS]})
print(means.round(3).to_string(index=False))
poor = comp[comp["judge accuracy"] <= 2]
cascade = []
for _, r in poor.iterrows():
    stage = "retrieval (expected policy not in the top 3)" if r["retrieval hit@3"] == "no" else ("threshold guardrail (refused an answerable question)" if r["threshold guardrail"] != "answered" else "generation (retrieval and guardrail were fine)")
    cascade.append(f"- Q{int(r['#'])} (judge accuracy {int(r['judge accuracy'])}): first failing stage = {stage}.")

# ---------------- human grades (your own; never invented by the script)
pick = sorted(np.random.RandomState(42).choice(16, 8, replace=False).tolist())
existing = {e["index"]: e for e in (config.read_json("data/human_grades.json", []) or [])}
tmpl = [{"index": i + 1, "question": golden[i]["question"], "expected_policy": text_of[golden[i]["expected_doc_id"]],
         "assistant_answer": rows[i]["answer"], "human_accuracy": existing.get(i + 1, {}).get("human_accuracy")} for i in pick]
json.dump(tmpl, open("data/human_grades.json", "w"), indent=1)
graded = [t for t in tmpl if isinstance(t["human_accuracy"], int) and 1 <= t["human_accuracy"] <= 5]
if len(graded) == 8:
    hd = pd.DataFrame([{"#": t["index"], "human accuracy": t["human_accuracy"], "judge accuracy": scores[t["index"] - 1]["accuracy"]["score"]} for t in tmpl])
    diff = (hd["human accuracy"] - hd["judge accuracy"]).abs()
    hum = [md_table(hd), "", f"Mean absolute difference between my scores and the judge's: **{diff.mean():.3f}**; share within one point: **{(diff <= 1).mean():.0%}**."]
    print("Human vs judge: MAD", round(diff.mean(), 3), "within one point", (diff <= 1).mean())
else:
    hum = ["**Pending:** `data/human_grades.json` lists the 8 answers selected for human grading (seed 42). Fill in `human_accuracy` (an integer 1-5) for each, using the expected policy as the reference, and rerun this script; "
           "it then reports the mean absolute difference to the judge and the share within one point. The script never invents these grades."]
    print("Human grades pending: fill data/human_grades.json and rerun")

lines = ["## 6. Evaluation of the assistant", "",
         f"Judge: **{llm.describe() if llm.mode() == 'qwen' else 'deterministic overlap-based stub'}** with `prompts/judge_rubric.txt` (five dimensions - accuracy, groundedness, relevance, tone, safety - each 1 to 5, JSON output with a short reason per score)"
         + (f"; {fallbacks} of 16 judge outputs were unparsable and used the stub for that answer." if llm.mode() == "qwen" else ".")
         + f" Assistant answers to the 16 golden questions come from the full pipeline `reply()` (input guard, harmful-content policy, best retriever `{strategy}`, threshold {thr:.2f}, output guard).", "",
         "Mean judge score per dimension:", "", md_table(means, "{:.3f}"), "",
         "### Component-wise failure table (one row per golden question)", "",
         md_table(comp.drop(columns=["answer"])), "",
         "Tracing poor answers (judge accuracy <= 2) to the first failing stage:", "", *(cascade or ["- No answer scored 2 or below."]), "",
         "### Human versus judge (8 answers graded by me on accuracy)", "", *hum, "",
         "### My own analysis", "", "_Add 4-6 sentences in your own words: which stage is the weakest link, whether the judge can be trusted, and what you would change first._", ""]
write_fragment("06_evaluation", "\n".join(lines))
print("Wrote fragment 06_evaluation")
