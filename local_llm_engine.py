"""
Unified local-LLM client used by Pipeline B (generator) and the LLM-as-a-Judge.

Backends (select with the LLM_BACKEND environment variable):
    hf         Hugging Face transformers, runs on GPU if available else CPU      (default)
    ollama     http://localhost:11434   (set RAG_MODEL / JUDGE_MODEL, e.g. llama3)
    lm_studio  http://localhost:1234    (set RAG_MODEL / JUDGE_MODEL)

Model selection
    generator : RAG_MODEL   (ollama / lm_studio)   HF_LLM_MODEL    (hf, default Qwen/Qwen2.5-3B-Instruct)
    judge     : JUDGE_MODEL (ollama / lm_studio)   JUDGE_HF_MODEL  (hf, default = generator model)

There is NO silent fallback any more: if Ollama / LM Studio is unreachable an error is raised, unless
ALLOW_HF_FALLBACK=1 is set, in which case a warning is printed and the HF model is used.
`describe(role)` / `last_model_used(role)` always report which model actually produced the text, so the
README, notebooks and results can state the true model.
"""
import os

import requests

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-3B-Instruct"
_hf_cache = {}
_last_used = {}


def _backend() -> str:
    return os.getenv("LLM_BACKEND", "hf").lower()


def _server_model(role: str) -> str:
    return os.getenv("JUDGE_MODEL" if role == "judge" else "RAG_MODEL", "llama3")


def _hf_model_id(role: str) -> str:
    gen = os.getenv("HF_LLM_MODEL", DEFAULT_HF_MODEL)
    return os.getenv("JUDGE_HF_MODEL", gen) if role == "judge" else gen


def describe(role: str = "rag") -> str:
    b = _backend()
    return f"hf:{_hf_model_id(role)}" if b == "hf" else f"{b}:{_server_model(role)}"


def last_model_used(role: str = "rag") -> str:
    return _last_used.get(role, describe(role))


# ------------------------------------------------------------------ HF
def _load_hf(model_id: str):
    if model_id in _hf_cache:
        return _hf_cache[model_id]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[LLM] Loading {model_id} on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model = model.to(device).eval()
    _hf_cache[model_id] = (tok, model)
    return tok, model


def _generate_hf(prompt: str, model_id: str, max_new_tokens: int) -> str:
    import torch

    tok, model = _load_hf(model_id)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


# ------------------------------------------------------------------ servers
def _generate_server(prompt: str, backend: str, model: str, max_new_tokens: int, json_mode: bool) -> str:
    timeout = int(os.getenv("LLM_TIMEOUT", "300"))
    if backend == "lm_studio":
        url = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1/chat/completions")
        resp = requests.post(url, json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 0.0, "max_tokens": max_new_tokens}, timeout=timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.0, "num_predict": max_new_tokens}}
    if json_mode:
        payload["format"] = "json"
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


# ------------------------------------------------------------------ public API
def generate(prompt: str, role: str = "rag", max_new_tokens: int = 160, json_mode: bool = False) -> str:
    """role = 'rag' (answer generator) or 'judge'."""
    backend = _backend()
    if backend == "hf":
        model_id = _hf_model_id(role)
        text = _generate_hf(prompt, model_id, max_new_tokens)
        _last_used[role] = f"hf:{model_id}"
        return text
    model = _server_model(role)
    try:
        text = _generate_server(prompt, backend, model, max_new_tokens, json_mode)
        _last_used[role] = f"{backend}:{model}"
        return text
    except Exception as exc:
        if os.getenv("ALLOW_HF_FALLBACK") == "1":
            model_id = _hf_model_id(role)
            print(f"[LLM] WARNING: {backend} failed ({exc}); falling back to hf:{model_id}")
            text = _generate_hf(prompt, model_id, max_new_tokens)
            _last_used[role] = f"hf:{model_id} (fallback)"
            return text
        raise RuntimeError(
            f"{backend} backend not reachable for model '{model}': {exc}. Start the server, or set "
            "LLM_BACKEND=hf (or ALLOW_HF_FALLBACK=1)."
        ) from exc


def generate_response(prompt: str, max_new_tokens: int = 160) -> str:
    """Backwards-compatible helper (always HF generator model)."""
    return _generate_hf(prompt, _hf_model_id("rag"), max_new_tokens)
