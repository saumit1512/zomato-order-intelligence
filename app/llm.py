"""Local language model access with an automatic deterministic fallback ("stub").

mode() returns "qwen" when Qwen 2.5 0.5B Instruct loaded through transformers, otherwise "stub".
generate(prompt) is only valid in "qwen" mode; callers branch on mode() and use their own stub logic.
"""
from app import config

_STATE = {"mode": None, "tok": None, "model": None, "note": ""}


def _load():
    if _STATE["mode"] is not None:
        return
    if config.force_stub():
        _STATE.update(mode="stub", note="FORCE_STUB=1")
        return
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        model = AutoModelForCausalLM.from_pretrained(config.LLM_MODEL)
        model.eval()
        torch.manual_seed(config.SEED)
        _STATE.update(mode="qwen", tok=tok, model=model, note=config.LLM_MODEL)
    except Exception as e:                       # no download / not enough memory / library problem
        _STATE.update(mode="stub", note=f"model could not be loaded ({type(e).__name__})")


def mode():
    _load()
    return _STATE["mode"]


def describe():
    _load()
    return ("local model " + _STATE["note"]) if _STATE["mode"] == "qwen" else ("deterministic stub (" + _STATE["note"] + ")")


def generate(prompt, max_new_tokens=60):
    """Greedy decoding (do_sample=False). With transformers 5.x apply_chat_template returns a BatchEncoding
    unless return_dict is requested, so we ask for return_dict=True and pass it on as **inputs."""
    import torch
    _load()
    assert _STATE["mode"] == "qwen", "generate() needs the real model"
    tok, model = _STATE["tok"], _STATE["model"]
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
