import json
import os
import pandas as pd
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1/chat/completions")
BACKEND = os.getenv("LLM_BACKEND", "ollama")  # "ollama" or "lm_studio"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama3")


def query_judge(prompt: str) -> dict:
    """Sends a deterministic prompt to the local LLM Judge and parses JSON."""
    try:
        if BACKEND == "lm_studio":
            payload = {
                "model": JUDGE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
            }
            response = requests.post(LM_STUDIO_URL, json=payload, timeout=60)
            response.raise_for_status()
            result_text = response.json()["choices"][0]["message"]["content"]
        else:
            payload = {
                "model": JUDGE_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 256},
            }
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            response.raise_for_status()
            result_text = response.json().get("response", "{}")

        start = result_text.find("{")
        end = result_text.rfind("}") + 1
        if start != -1 and end != 0:
            result_text = result_text[start:end]
        return json.loads(result_text)
    except Exception as e:
        return {"score": None, "reason": f"Judge Error: {str(e)}"}


def evaluate_faithfulness(context: str, question: str, answer: str) -> dict:
    """Evaluates whether the generated answer is strictly grounded in the context."""
    prompt = f"""You are a strict, objective RAG Faithfulness Evaluator.
Evaluate whether the Generated Answer is 100% supported by the provided Context.

Rules:
- Score 1.0: Every claim in the answer is directly supported by the Context, OR the Context lacks the answer and the model correctly replied "Unanswerable".
- Score 0.5: The answer is partially supported by the Context, or hedges unnecessarily despite clear context.
- Score 0.0: The answer contains hallucinations, outside knowledge, contradicts the Context, or falsely claims "Unanswerable" when the answer is clearly in the Context.

Context:
{context}

Question:
{question}

Generated Answer:
{answer}

Respond strictly in JSON format with two keys:
{{"score": <float: 0.0, 0.5, or 1.0>, "reason": "<one concise sentence explaining the score>"}}
"""
    return query_judge(prompt)


def evaluate_answer_relevance(question: str, answer: str) -> dict:
    """Evaluates how directly and concisely the answer addresses the question."""
    prompt = f"""You are a strict Answer Relevance Evaluator for conversational QA.
Evaluate how directly and concisely the Generated Answer addresses the Question.

Rules:
- Score 1.0: Directly answers the question with zero fluff, preamble, or off-topic content (or cleanly outputs "Unanswerable" if unanswerable).
- Score 0.5: Answers the question correctly but includes unnecessary conversational filler, wordiness, or tangential details.
- Score 0.0: Off-topic, evasive, or fails to address what was asked.

Question:
{question}

Generated Answer:
{answer}

Respond strictly in JSON format with two keys:
{{"score": <float: 0.0, 0.5, or 1.0>, "reason": "<one concise sentence explaining the score>"}}
"""
    return query_judge(prompt)


def run_judge_pipeline(pipeline_b_results: list) -> pd.DataFrame:
    """Runs Faithfulness and Answer Relevance across Pipeline B outputs."""
    records = []
    for idx, row in enumerate(pipeline_b_results):
        ctx = row["context"]
        q = row["question"]
        ans = row["generated_answer"]
        is_unanswerable_gt = row.get("is_unanswerable", False)

        faith_res = evaluate_faithfulness(ctx, q, ans)
        rel_res = evaluate_answer_relevance(q, ans)

        records.append({
            "sample_id": idx + 1,
            "is_unanswerable_gt": is_unanswerable_gt,
            "question": q,
            "generated_answer": ans,
            "faithfulness_score": faith_res.get("score"),
            "faithfulness_reason": faith_res.get("reason"),
            "relevance_score": rel_res.get("score"),
            "relevance_reason": rel_res.get("reason"),
        })

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    input_path = "sample_pipeline_b_outputs.json"
    if os.path.exists(input_path):
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        results_df = run_judge_pipeline(data)
        results_df.to_csv("judge_evaluation_results.csv", index=False)
        print("Saved judge_evaluation_results.csv")
        print(results_df[["sample_id", "is_unanswerable_gt", "faithfulness_score", "relevance_score"]])
    else:
        print(f"Input file {input_path} not found.")
