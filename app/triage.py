"""Ticket triage: classify_ticket(text, prompt) with greedy decoding, JSON parsing and label validation."""
import json
import re

from app import config, llm

LABELS = config.LABELS

# sparse keyword rules used by the deterministic stub when the language model is unavailable
_KW0 = {"delivery_delay": ["late", "waiting"], "refund": ["refund", "money back"], "wrong_item": ["wrong", "missing"],
        "payment_failure": ["payment", "deducted"], "food_quality": ["cold", "bad"], "account": ["account", "otp"]}
_EX = re.compile(r'Ticket: "(.*?)"\s*\nAnswer: \{"category": "(\w+)"\}')


def load_prompt(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def render(prompt, text):
    return prompt.replace("{ticket}", text)       # plain replace: the template contains JSON braces


def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _stub(text, prompt):
    """Zero-shot stub: sparse keywords only (no match -> empty, i.e. invalid output).
    Few-shot stub (the prompt contains worked examples): keywords plus similarity to the examples in the prompt."""
    t = text.lower()
    score = {c: sum(k in t for k in ks) for c, ks in _KW0.items()}
    examples = _EX.findall(prompt)
    if examples:
        tt = _tokens(text)
        for ex_text, ex_label in examples:
            et = _tokens(ex_text)
            sim = len(tt & et) / max(1, len(tt | et))
            score[ex_label] += 3 * sim
    best = max(LABELS, key=lambda c: (score[c], -LABELS.index(c)))
    if score[best] <= 0:
        return ""                                   # the stub "does not know": counted as an invalid output
    return json.dumps({"category": best})


def parse_label(raw):
    """Return the label if raw contains JSON with a valid 'category', else None."""
    m = re.search(r"\{.*?\}", raw or "", flags=re.S)
    if not m:
        return None
    try:
        label = json.loads(m.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def classify_ticket_raw(text, prompt):
    filled = render(prompt, text)
    raw = llm.generate(filled, max_new_tokens=30) if llm.mode() == "qwen" else _stub(text, prompt)
    return parse_label(raw), raw


def classify_ticket(text, prompt):
    """Label (one of the six) or None when the output is unparsable or invalid - counted as an error."""
    return classify_ticket_raw(text, prompt)[0]
