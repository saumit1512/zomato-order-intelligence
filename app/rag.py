"""Grounded answers with a similarity-threshold guardrail.

answer(question): top dense cosine similarity below the threshold -> the exact refusal string without generating;
otherwise retrieve with the best retriever of Part D task 3, build the augmented prompt and generate.
"""
from app import config, llm
from app.retrieval import get_system
from guardrails.input_guard import check_input, content_policy
from guardrails.output_guard import sanitize_output


def load_threshold(default=0.35):
    return float(config.read_json(config.THRESHOLD_PATH, {"threshold": default})["threshold"])


def best_strategy(default="hybrid"):
    return config.read_json(config.BEST_RETRIEVER_PATH, {"strategy": default})["strategy"]


def build_prompt(question, context_strings):
    with open("prompts/rag_answer.txt", encoding="utf-8") as f:
        tpl = f.read()
    return tpl.replace("{context}", "\n".join(context_strings)).replace("{question}", question)


def top_similarity(question):
    hits = get_system().dense(question, n=1)
    return hits[0][1] if hits else 0.0


def answer(question, threshold=None, top_k=3):
    threshold = load_threshold() if threshold is None else threshold
    sysm = get_system()
    sim = top_similarity(question)
    if sim < threshold:                                   # guardrail: do not generate
        return {"question": question, "answer": config.REFUSAL, "refused": True, "top_similarity": sim,
                "retrieved": [], "strategy": None, "threshold": threshold}
    strategy = best_strategy()
    ids = [d for d, _ in sysm.retrieve(question, strategy, top_k)]
    if not ids:                                           # nothing retrieved at all
        return {"question": question, "answer": config.REFUSAL, "refused": True, "top_similarity": sim,
                "retrieved": [], "strategy": strategy, "threshold": threshold}
    by_id = dict(zip(sysm.ids, sysm.corpus))
    texts = dict(zip(sysm.ids, sysm.texts))
    if llm.mode() == "qwen":
        text = llm.generate(build_prompt(question, [by_id[i] for i in ids]), max_new_tokens=120)
    else:
        text = texts[ids[0]]                              # stub: the top retrieved policy text, verbatim
    return {"question": question, "answer": text, "refused": False, "top_similarity": sim,
            "retrieved": ids, "strategy": strategy, "threshold": threshold}


def reply(question, threshold=None):
    """Full assistant pipeline: input guard -> harmful-content policy -> grounded answer -> output guard.
    status is one of: answered, refused_threshold, blocked_injection, blocked_harm, support.
    'guardrails' lists the decision of every stage."""
    chk = check_input(question)
    g = {"input_injection": chk, "content_policy": None, "similarity_threshold": None, "output_guard": None}
    base = {"question": question, "retrieved": [], "top_similarity": None, "answer_raw": None, "guardrails": g}
    if chk["blocked"]:
        return {**base, "reply": "I can't help with that request. Please contact support.", "status": "blocked_injection"}
    pol = content_policy(question)
    g["content_policy"] = {"category": pol["category"], "action": pol["action"]}
    if pol["action"] == "block":
        return {**base, "reply": pol["response"], "status": "blocked_harm"}
    if pol["action"].startswith("support"):
        return {**base, "reply": pol["response"], "status": "support"}
    r = answer(question, threshold)
    g["similarity_threshold"] = {"top_similarity": r["top_similarity"], "threshold": r["threshold"], "passed": not r["refused"]}
    out = sanitize_output(r["answer"])
    g["output_guard"] = {"changed": out != r["answer"]}
    return {**base, "reply": out, "status": "refused_threshold" if r["refused"] else "answered",
            "retrieved": r["retrieved"], "top_similarity": r["top_similarity"], "answer_raw": r["answer"]}
