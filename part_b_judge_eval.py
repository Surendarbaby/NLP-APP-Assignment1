"""
Task 2 - Part II: LLM-as-a-Judge Evaluation for Pipeline B (Member 4: Surendar)
Implements Faithfulness (Groundedness) and Answer Relevance via deterministic LLM-as-a-Judge.
"""
import json
import os
import pandas as pd
import requests

BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama", "lm_studio", or "hf"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1/chat/completions")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama3")


def query_llm_judge(prompt: str) -> dict:
    raw_text = ""
    try:
        if BACKEND == "hf":
            from local_llm_engine import generate_response
            raw_text = generate_response(prompt, max_new_tokens=160)
        elif BACKEND == "lm_studio":
            resp = requests.post(
                LM_STUDIO_URL,
                json={"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 256},
                timeout=15,
            )
            resp.raise_for_status()
            raw_text = resp.json()["choices"][0]["message"]["content"]
        else:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": JUDGE_MODEL, "prompt": prompt, "format": "json", "stream": False, "options": {"temperature": 0.0, "num_predict": 256}},
                timeout=15,
            )
            resp.raise_for_status()
            raw_text = resp.json().get("response", "{}")
    except Exception:
        try:
            from local_llm_engine import generate_response
            raw_text = generate_response(prompt, max_new_tokens=160)
        except Exception as e:
            return {"score": None, "reason": f"Judge Error: {str(e)}"}

    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start != -1 and end != 0:
            raw_text = raw_text[start:end]
        parsed = json.loads(raw_text)
        return {
            "score": float(parsed.get("score")) if parsed.get("score") is not None else None,
            "reason": str(parsed.get("reason", "")),
        }
    except Exception as e:
        return {"score": None, "reason": f"Parse Error: {str(e)}"}


def judge_faithfulness(context: str, question: str, generated_answer: str) -> dict:
    prompt = f"""You are an impartial, strict LLM-as-a-Judge evaluating RAG Faithfulness (Groundedness).
Verify whether the Generated Answer is strictly derived ONLY from the Provided Context without hallucinating.

Scoring Rubric:
- 1.0: Every statement in the Generated Answer is 100% entailed by the Provided Context, OR the Context lacks the answer and the model properly output "Unanswerable".
- 0.5: Partially grounded in the Context, or hedges unnecessarily.
- 0.0: Introduces unsupported facts/hallucinations, contradicts the Context, or outputs "Unanswerable" when the answer is clearly in the Context.

Provided Context:
{context}

Question:
{question}

Generated Answer:
{generated_answer}

Output ONLY valid JSON with no markdown: {{"score": 1.0, "reason": "one concise sentence"}}"""
    return query_llm_judge(prompt)


def judge_answer_relevance(question: str, generated_answer: str) -> dict:
    prompt = f"""You are an impartial, strict LLM-as-a-Judge evaluating Answer Relevance independent of any context source.

Scoring Rubric:
- 1.0: Directly and concisely answers the Question with zero filler or circular phrasing (or cleanly states "Unanswerable").
- 0.5: Addresses the question but contains redundant wording or conversational fluff.
- 0.0: Misses the core question, answers a different question, or is evasive.

Question:
{question}

Generated Answer:
{generated_answer}

Output ONLY valid JSON with no markdown: {{"score": 1.0, "reason": "one concise sentence"}}"""
    return query_llm_judge(prompt)


def evaluate_pipeline_b(pipeline_b_outputs: list) -> pd.DataFrame:
    rows = []
    for idx, item in enumerate(pipeline_b_outputs, start=1):
        ctx = item.get("retrieved_context") or item["context"]
        faith = judge_faithfulness(ctx, item["question"], item["generated_answer"])
        rel = judge_answer_relevance(item["question"], item["generated_answer"])
        rows.append({
            "sample_id": item.get("sample_id", idx),
            "story_id": item.get("story_id"),
            "turn_id": item.get("turn_id"),
            "is_unanswerable": item.get("is_unanswerable", False),
            "question": item["question"],
            "ground_truth_answer": item.get("ground_truth_answer", ""),
            "generated_answer": item["generated_answer"],
            "faithfulness_score": faith["score"],
            "faithfulness_reason": faith["reason"],
            "relevance_score": rel["score"],
            "relevance_reason": rel["reason"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    with open("data/pipeline_b_outputs.json", "r", encoding="utf-8") as f:
        outputs = json.load(f)
    df = evaluate_pipeline_b(outputs)
    df.to_csv("data/part_b_judge_scores.csv", index=False)
