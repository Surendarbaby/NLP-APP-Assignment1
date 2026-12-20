"""
Pipeline B: Generative / RAG QA Architecture (Member 3: Sanam)
Retrieves top evidence sentences via TF-IDF cosine similarity and queries a local LLM
(Ollama / LM Studio, with automatic fallback to local_llm_engine.py on GPU/CPU).
"""
import json
import math
import os
import re
from collections import Counter
import requests

BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama", "lm_studio", or "hf"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1/chat/completions")
RAG_MODEL = os.getenv("RAG_MODEL", "llama3")


def chunk_passage(passage: str, chunk_size: int = 3, overlap: int = 1) -> list:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
    if len(sentences) <= chunk_size:
        return [passage]
    step = max(1, chunk_size - overlap)
    return [" ".join(sentences[i : i + chunk_size]) for i in range(0, len(sentences), step)]


def retrieve_top_chunks(passage: str, query: str, top_n: int = 3) -> str:
    chunks = chunk_passage(passage, chunk_size=3, overlap=1)
    if len(chunks) <= top_n:
        return passage

    tokenize = lambda text: re.findall(r"\w+", text.lower())
    docs_tokens = [tokenize(c) for c in chunks]
    q_tokens = tokenize(query)

    df = Counter(t for toks in docs_tokens for t in set(toks))
    N = len(chunks)
    q_tf = Counter(q_tokens)
    scored = []
    for idx, toks in enumerate(docs_tokens):
        d_tf = Counter(toks)
        dot = sum(
            (freq * (math.log((N + 1) / (df[term] + 1)) + 1.0))
            * (d_tf[term] * (math.log((N + 1) / (df[term] + 1)) + 1.0))
            for term, freq in q_tf.items()
        )
        norm_q = math.sqrt(sum((f * (math.log((N + 1) / (df[t] + 1)) + 1.0)) ** 2 for t, f in q_tf.items())) + 1e-9
        norm_d = math.sqrt(sum((f * (math.log((N + 1) / (df[t] + 1)) + 1.0)) ** 2 for t, f in d_tf.items())) + 1e-9
        scored.append((dot / (norm_q * norm_d), idx, chunks[idx]))

    top_selected = sorted(scored, key=lambda x: x[0], reverse=True)[:top_n]
    top_selected.sort(key=lambda x: x[1])
    return "\n\n".join([c[2] for c in top_selected])


def build_rag_prompt(retrieved_context: str, history: list, question: str) -> str:
    hist_text = "\n".join([f"Q: {h['question']}\nA: {h['answer']}" for h in history])
    return f"""You are a precise, strictly grounded Question Answering assistant.
Read the Retrieved Context and Conversation History carefully, then answer the Question.

CRITICAL RULES:
1. Base your answer EXCLUSIVELY on the Retrieved Context provided below. Do NOT use any outside knowledge or assumptions.
2. If the answer is NOT explicitly stated or directly supported in the Retrieved Context, output ONLY the exact word: Unanswerable
3. Keep your answer direct, factual, and concise (1 sentence maximum) with no conversational filler.

Retrieved Context:
{retrieved_context}

Conversation History:
{hist_text if hist_text else "None"}

Question:
{question}

Answer:"""


def call_local_llm(prompt: str) -> str:
    if BACKEND == "hf":
        from local_llm_engine import generate_response
        return generate_response(prompt, max_new_tokens=80)

    try:
        if BACKEND == "lm_studio":
            resp = requests.post(
                LM_STUDIO_URL,
                json={"model": RAG_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 128},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": RAG_MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.0, "num_predict": 128}},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
    except Exception:
        from local_llm_engine import generate_response
        return generate_response(prompt, max_new_tokens=80)


def run_pipeline_b(records: list) -> list:
    outputs = []
    for idx, rec in enumerate(records, start=1):
        search_query = " ".join([h["question"] for h in rec["history"]] + [rec["question"]])
        retrieved_ctx = retrieve_top_chunks(rec["context"], search_query, top_n=3)
        prompt = build_rag_prompt(retrieved_ctx, rec["history"], rec["question"])
        generated = call_local_llm(prompt)

        if generated.lower().strip(" .!\"'") == "unanswerable":
            generated = "Unanswerable"

        outputs.append({
            "sample_id": idx,
            "story_id": rec["story_id"],
            "turn_id": rec["turn_id"],
            "source": rec["source"],
            "context": rec["context"],
            "retrieved_context": retrieved_ctx,
            "history": rec["history"],
            "question": rec["question"],
            "ground_truth_answer": rec["ground_truth_answer"],
            "generated_answer": generated,
            "is_unanswerable": rec["is_unanswerable"],
        })
        print(f"[{idx}/{len(records)}] Q: {rec['question']} -> Pred: {generated} (GT: {rec['ground_truth_answer']})")
    return outputs


if __name__ == "__main__":
    with open("data/coqa_eval_turns.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    rag_outputs = run_pipeline_b(records)
    with open("data/pipeline_b_outputs.json", "w", encoding="utf-8") as f:
        json.dump(rag_outputs, f, indent=2)
