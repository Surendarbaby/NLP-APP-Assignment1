"""
Local / Fallback LLM Inference Engine (Member 3 & Member 4)
Loads Qwen/Qwen2.5-3B-Instruct via Hugging Face Transformers for deterministic
text and JSON generation when Ollama / LM Studio is unavailable (e.g., Google Colab).
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("HF_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
_tokenizer = None
_model = None


def generate_response(prompt: str, max_new_tokens: int = 160) -> str:
    global _tokenizer, _model
    if _model is None:
        use_cuda = torch.cuda.is_available()
        dtype = torch.float16 if use_cuda else torch.float32
        print(f"[Local LLM Engine] Loading {MODEL_ID} (cuda={use_cuda})...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=dtype,
            device_map="auto" if use_cuda else None,
        )
        if not use_cuda:
            _model = _model.to("cpu")
        _model.eval()

    messages = [{"role": "user", "content": prompt}]
    text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer([text], return_tensors="pt").to(_model.device)
    with torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generated_ids = out[0][len(inputs.input_ids[0]):]
    return _tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
