"""
Pipeline B: Generative / RAG QA Architecture (Member 3: Sanam)

Retrieval : sentence chunks (3 sentences, overlap 1) ranked by TF-IDF cosine against the question + recent history.
Generator : any local LLM through local_llm_engine.py (Ollama / LM Studio / Hugging Face).
Abstention: the model is prompted to answer exactly "Unanswerable" when the context does not support an answer.

Extra diagnostics stored with every answer:
    evidence_covered  did the retrieved chunks contain the gold evidence? (separates retrieval failures from LLM failures)
    abstained         did the pipeline output "Unanswerable"?
    model_used        the model that really produced the answer
"""
import json
import math
import random
import re
from collections import Counter

import local_llm_engine as llm


def chunk_passage(passage: str, chunk_size: int = 3, overlap: int = 1) -> list:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
    if len(sentences) <= chunk_size:
        return [passage]
    step = max(1, chunk_size - overlap)
    return [" ".join(sentences[i: i + chunk_size]) for i in range(0, len(sentences), step)]


def retrieve_top_chunks(passage: str, query: str, top_n: int = 4) -> str:
    """TF-IDF cosine ranking of chunks (implemented without external libraries)."""
    chunks = chunk_passage(passage, chunk_size=3, overlap=1)
    if len(chunks) <= top_n:
        return passage

    tokenize = lambda text: re.findall(r"\w+", text.lower())
    docs_tokens = [tokenize(c) for c in chunks]
    q_tf = Counter(tokenize(query))
    df = Counter(t for toks in docs_tokens for t in set(toks))
    n_docs = len(chunks)
    idf = lambda t: math.log((n_docs + 1) / (df[t] + 1)) + 1.0

    q_norm = math.sqrt(sum((f * idf(t)) ** 2 for t, f in q_tf.items())) + 1e-9
    scored = []
    for idx, toks in enumerate(docs_tokens):
        d_tf = Counter(toks)
        dot = sum((f * idf(t)) * (d_tf[t] * idf(t)) for t, f in q_tf.items())
        d_norm = math.sqrt(sum((f * idf(t)) ** 2 for t, f in d_tf.items())) + 1e-9
        scored.append((dot / (q_norm * d_norm), idx, chunks[idx]))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:top_n]
    top.sort(key=lambda x: x[1])  # restore story order
    return "\n\n".join(c[2] for c in top)


def build_rag_prompt(retrieved_context: str, history: list, question: str) -> str:
    hist_text = "\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in history)
    return f"""You are a precise, strictly grounded question answering assistant for a conversation about a story.

RULES
1. Use ONLY the Retrieved Context. Do not use outside knowledge or guesses.
2. Answer yes/no questions with "Yes" or "No" when the context states or clearly implies the answer.
3. Questions may use pronouns or be short ("What?", "Which one?"); resolve them with the Conversation History.
4. If the Retrieved Context does not contain enough information to answer, reply with exactly one word: Unanswerable
5. Otherwise reply with a short answer (a few words, at most one sentence). No explanations.

Examples
Context: Tom has a red kite. He flew it at the park on Sunday.
Q: What colour was the kite?  A: Red
Q: Did Tom fly the kite?  A: Yes
Q: Who gave Tom the kite?  A: Unanswerable

Retrieved Context:
{retrieved_context}

Conversation History:
{hist_text if hist_text else "None"}

Question: {question}
Answer:"""


def is_abstention(text: str) -> bool:
    return re.match(r"^\W*unanswerable\b", text.strip().lower()) is not None


def evidence_covered(evidence: str, retrieved: str, threshold: float = 0.8) -> bool:
    """True if >= threshold of the gold-evidence tokens occur in the retrieved text (None-safe)."""
    toks = re.findall(r"\w+", evidence.lower())
    if not toks:
        return None
    have = set(re.findall(r"\w+", retrieved.lower()))
    return sum(t in have for t in toks) / len(toks) >= threshold


def select_eval_subset(records: list, n_answerable: int = 30, n_unanswerable: int = 15, seed: int = 42) -> list:
    """Random (seeded) sample across stories, so that the subset is not just the first story or two."""
    rng = random.Random(seed)
    ans = [r for r in records if not r["is_unanswerable"]]
    unans = [r for r in records if r["is_unanswerable"]]
    rng.shuffle(ans)
    rng.shuffle(unans)
    subset = ans[:n_answerable] + unans[:n_unanswerable]
    if len(unans) < n_unanswerable:
        print(f"[select_eval_subset] only {len(unans)} unanswerable turns available (wanted {n_unanswerable}); "
              "load more stories to enlarge the pool.")
    return subset


def run_pipeline_b(records: list, top_n: int = 4, verbose: bool = True) -> list:
    outputs = []
    for idx, rec in enumerate(records, start=1):
        recent = rec["history"][-2:]
        search_query = " ".join([f"{h['question']} {h['answer']}" for h in recent] + [rec["question"]])
        retrieved = retrieve_top_chunks(rec["context"], search_query, top_n=top_n)
        raw = llm.generate(build_rag_prompt(retrieved, rec["history"], rec["question"]), role="rag", max_new_tokens=80)
        raw = raw.strip().splitlines()[0].strip() if raw.strip() else ""
        abstained = is_abstention(raw)
        generated = "Unanswerable" if abstained else raw

        outputs.append({
            "sample_id": idx, "story_id": rec["story_id"], "turn_id": rec["turn_id"], "source": rec["source"],
            "context": rec["context"], "retrieved_context": retrieved, "history": rec["history"],
            "question": rec["question"], "ground_truth_answer": rec["ground_truth_answer"],
            "evidence_span": rec.get("evidence_span", ""),
            "evidence_covered": evidence_covered(rec.get("evidence_span", ""), retrieved),
            "generated_answer": generated, "abstained": abstained,
            "is_unanswerable": rec["is_unanswerable"], "model_used": llm.last_model_used("rag"),
        })
        if verbose:
            print(f"[{idx}/{len(records)}] Q: {rec['question']} -> Pred: {generated} (GT: {rec['ground_truth_answer']})")
    return outputs


if __name__ == "__main__":
    with open("data/coqa_eval_turns.json", "r", encoding="utf-8") as f:
        pool = json.load(f)
    subset = select_eval_subset(pool)
    print(f"Generator: {llm.describe('rag')} | {len(subset)} turns")
    outs = run_pipeline_b(subset)
    with open("data/pipeline_b_outputs.json", "w", encoding="utf-8") as f:
        json.dump(outs, f, indent=2)
