"""
Task 2 - Part II: LLM-as-a-Judge Evaluation for Pipeline B (Member 4: Surendar)

Two evaluation dimensions
  1. Faithfulness (Groundedness): is every claim of the answer entailed by the retrieved context?
  2. Answer Relevance           : does the answer address the question (judged WITHOUT the context),
                                  penalising evasive, redundant or circular phrasing.

Design decisions (all fixes over the first submission)
  * The judge writes its `reason` BEFORE the `verdict`, and the verdict is a label
    (supported / partially_supported / unsupported ...), which small models handle better than raw numbers.
    The JSON template no longer contains example text that the model could copy back.
  * An abstention ("Unanswerable") makes no factual claim, so it is vacuously faithful (1.0) and is NOT sent to
    the LLM. Whether the abstention was CORRECT is a different question, measured against the gold labels
    (abstention precision / recall, false-abstention rate). Relevance is computed over answered questions only.
  * A deterministic circularity check (answer mostly repeats the question) caps relevance at 0.5.
  * Judge scores are validated against CoQA gold labels (agreement / correlation) so the judge itself is evaluated.
  * Use a DIFFERENT model as judge if possible (JUDGE_MODEL / JUDGE_HF_MODEL) to avoid self-preference.
"""
import json
import re

import pandas as pd

import local_llm_engine as llm
from part_a_metrics import is_yes_no, normalize_answer, token_f1

FAITH_LABELS = {"supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0}
REL_LABELS = {"direct": 1.0, "partial": 0.5, "irrelevant": 0.0}


# --------------------------------------------------------------------------- #
# Judge call + robust parsing
# --------------------------------------------------------------------------- #
def _parse_verdict(raw: str, labels: dict):
    """Return (verdict, reason) or (None, error). Tries JSON first, then label keywords."""
    reason = ""
    start, end = raw.find("{"), raw.rfind("}") + 1
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start:end])
            reason = str(parsed.get("reason", "")).strip()
            v = str(parsed.get("verdict", "")).strip().lower().replace(" ", "_").replace("-", "_")
            if v in labels:
                return v, reason
        except Exception:
            pass
    low = raw.lower().replace(" ", "_")
    # longest / most specific labels first ('unsupported' contains 'supported')
    for lab in sorted(labels, key=len, reverse=True):
        if lab in low:
            return lab, reason or "label recovered from free text"
    return None, f"Parse Error: {raw[:120]!r}"


def query_llm_judge(prompt: str, labels: dict, retries: int = 1) -> dict:
    last = ""
    for _ in range(retries + 1):
        raw = llm.generate(prompt, role="judge", max_new_tokens=200, json_mode=True)
        verdict, reason = _parse_verdict(raw, labels)
        if verdict is not None:
            return {"score": labels[verdict], "verdict": verdict, "reason": reason, "parse_ok": True}
        last = reason
    return {"score": None, "verdict": None, "reason": last, "parse_ok": False}


# --------------------------------------------------------------------------- #
# Judges
# --------------------------------------------------------------------------- #
def judge_faithfulness(context: str, question: str, generated_answer: str) -> dict:
    prompt = f"""You are a strict fact-checker. Decide whether the ANSWER is supported by the CONTEXT only.
Ignore what you know about the world; a claim counts as supported only if the CONTEXT states or clearly implies it.

Verdicts
- supported: every claim in the ANSWER is stated or clearly implied by the CONTEXT.
- partially_supported: some claims are supported, others are missing from the CONTEXT.
- unsupported: the ANSWER contradicts the CONTEXT or adds facts that are not in the CONTEXT.

Example
CONTEXT: Tom has a red kite. He flew it at the park on Sunday.
QUESTION: Where did Tom fly the kite?
ANSWER: At the beach
-> {{"reason": "The context says the park, not the beach.", "verdict": "unsupported"}}

CONTEXT:
{context}

QUESTION: {question}
ANSWER: {generated_answer}

Think about the claims first, then reply with JSON only, with keys in this order: "reason" (one sentence), then "verdict"
(one of: supported, partially_supported, unsupported)."""
    return query_llm_judge(prompt, FAITH_LABELS)


def judge_answer_relevance(question: str, generated_answer: str) -> dict:
    prompt = f"""You are a strict evaluator of answer relevance. You see only a QUESTION and an ANSWER (no source text).
Do NOT check whether the answer is factually true. Check only whether it addresses what was asked.

Verdicts
- direct: the ANSWER directly and concisely answers the QUESTION.
- partial: it addresses the question but is vague, incomplete, padded with filler, or repeats the question in circular wording.
- irrelevant: it answers a different question, is evasive, or does not address the question.

Example
QUESTION: What colour was the kite?
ANSWER: The kite was a kite that had a colour
-> {{"reason": "Circular wording that never states a colour.", "verdict": "irrelevant"}}

QUESTION: {question}
ANSWER: {generated_answer}

Reply with JSON only, with keys in this order: "reason" (one sentence), then "verdict" (one of: direct, partial, irrelevant)."""
    return query_llm_judge(prompt, REL_LABELS)


_STOP = set("a an the is was were are be to of in on at and or it its he she they them his her their this that "
            "did do does what who whom where when which why how with for as by from".split())


def lexical_redundancy(question: str, answer: str) -> float:
    """Share of the answer's content words that merely repeat the question (0 = none, 1 = pure echo)."""
    q = {t for t in normalize_answer(question).split() if t not in _STOP}
    a = [t for t in normalize_answer(answer).split() if t not in _STOP]
    if not a:
        return 0.0
    return sum(t in q for t in a) / len(a)


# --------------------------------------------------------------------------- #
# Evaluation loop
# --------------------------------------------------------------------------- #
def evaluate_pipeline_b(pipeline_b_outputs: list, verbose: bool = True) -> pd.DataFrame:
    rows = []
    for idx, item in enumerate(pipeline_b_outputs, start=1):
        ctx = item.get("retrieved_context") or item["context"]
        answer = item["generated_answer"]
        abstained = bool(item.get("abstained", answer.strip().lower() == "unanswerable"))
        gold = item.get("ground_truth_answer", "")
        gold_unans = bool(item.get("is_unanswerable", False))

        if abstained:
            faith = {"score": 1.0, "verdict": "abstained", "reason": "Abstention makes no factual claim.", "parse_ok": True}
            rel = {"score": float("nan"), "verdict": "abstained", "reason": "Not scored: no answer given.", "parse_ok": True}
            circular = False
            redundancy = 0.0
        else:
            faith = judge_faithfulness(ctx, item["question"], answer)
            rel = judge_answer_relevance(item["question"], answer)
            redundancy = lexical_redundancy(item["question"], answer)
            circular = redundancy >= 0.6 and len(answer.split()) >= 4
            if circular and rel["score"] is not None:
                rel = {**rel, "score": min(rel["score"], 0.5), "reason": rel["reason"] + " [capped: circular wording]"}

        f1 = 0.0 if gold_unans else token_f1(answer, gold) if not abstained else 0.0
        if abstained:
            correct = gold_unans
        else:
            correct = (not gold_unans) and f1 >= 0.5
        rows.append({
            "sample_id": item.get("sample_id", idx), "story_id": item.get("story_id"), "turn_id": item.get("turn_id"),
            "is_unanswerable": gold_unans, "is_yes_no": (not gold_unans) and is_yes_no(item),
            "question": item["question"], "ground_truth_answer": gold, "generated_answer": answer,
            "abstained": abstained, "evidence_covered": item.get("evidence_covered"),
            "gold_f1": round(f1, 4), "gold_correct": bool(correct),
            "faithfulness_score": faith["score"], "faithfulness_verdict": faith["verdict"],
            "faithfulness_reason": faith["reason"], "faithfulness_judged": not abstained,
            "relevance_score": rel["score"], "relevance_verdict": rel["verdict"], "relevance_reason": rel["reason"],
            "lexical_redundancy": round(redundancy, 3), "circular": circular,
            "judge_parse_ok": faith["parse_ok"] and rel["parse_ok"], "judge_model": llm.last_model_used("judge"),
        })
        if verbose:
            print(f"[judge {idx}/{len(pipeline_b_outputs)}] faith={faith['score']} rel={rel['score']} | {answer[:50]}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def qa_quality_report(df: pd.DataFrame) -> dict:
    """Task-level quality of Pipeline B against CoQA gold (independent of the LLM judge)."""
    ans, un = df[~df.is_unanswerable], df[df.is_unanswerable]
    answered_ans = ans[~ans.abstained]
    abst_total = int(df.abstained.sum())
    tp = int(un.abstained.sum())
    fp = int(ans.abstained.sum())  # abstained although an answer exists
    out = {
        "n_answerable": len(ans), "n_unanswerable": len(un),
        "false_abstention_rate_on_answerable": float(ans.abstained.mean()) if len(ans) else float("nan"),
        "f1_on_answerable_abstain_as_zero": float(ans.gold_f1.mean()) if len(ans) else float("nan"),
        "f1_on_answered_only": float(answered_ans.gold_f1.mean()) if len(answered_ans) else float("nan"),
        "correct_rate_on_answerable": float(ans.gold_correct.mean()) if len(ans) else float("nan"),
        "abstention_recall": tp / len(un) if len(un) else float("nan"),
        "abstention_precision": tp / abst_total if abst_total else float("nan"),
        "hallucination_rate_on_unanswerable": float((~un.abstained).mean()) if len(un) else float("nan"),
        "false_abstentions": fp,
    }
    if "evidence_covered" in df and ans.evidence_covered.notna().any():
        cov = ans[ans.evidence_covered.astype(object) == True]  # noqa: E712
        unc = ans[ans.evidence_covered.astype(object) == False]  # noqa: E712
        out["retrieval_covered_rate"] = float(len(cov) / (len(cov) + len(unc))) if len(cov) + len(unc) else float("nan")
        out["abstention_rate_when_evidence_retrieved"] = float(cov.abstained.mean()) if len(cov) else float("nan")
        out["abstention_rate_when_evidence_missing"] = float(unc.abstained.mean()) if len(unc) else float("nan")
    yn = ans[ans.is_yes_no]
    out["yes_no_false_abstention_rate"] = float(yn.abstained.mean()) if len(yn) else float("nan")
    return out


def summarize_judge(df: pd.DataFrame) -> dict:
    answered = df[~df.abstained]
    return {
        "n": len(df), "n_answered": len(answered), "n_abstained": int(df.abstained.sum()),
        "faithfulness_answered_only": float(answered.faithfulness_score.mean()) if len(answered) else float("nan"),
        "faithfulness_overall_abstain_as_1": float(df.faithfulness_score.mean()),
        "relevance_answered_only": float(answered.relevance_score.mean()) if len(answered) else float("nan"),
        "relevance_distribution": answered.relevance_verdict.value_counts().to_dict(),
        "faithfulness_distribution": answered.faithfulness_verdict.value_counts().to_dict(),
        "judge_parse_failures": int((~df.judge_parse_ok).sum()),
        "circular_flagged": int(df.circular.sum()),
        "judge_model": df.judge_model.iloc[0] if len(df) else "",
    }


def judge_gold_agreement(df: pd.DataFrame) -> dict:
    """How well do the judge scores agree with CoQA gold? (validates the LLM-as-a-Judge itself)"""
    a = df[~df.abstained & df.faithfulness_score.notna()]
    out = {"n_answered": len(a)}
    if len(a) < 3:
        return out
    good, bad = a[a.gold_correct], a[~a.gold_correct]
    out["faithfulness_when_gold_correct"] = float(good.faithfulness_score.mean()) if len(good) else float("nan")
    out["faithfulness_when_gold_wrong"] = float(bad.faithfulness_score.mean()) if len(bad) else float("nan")
    out["pearson_faithfulness_vs_gold_f1"] = float(a.faithfulness_score.corr(a.gold_f1)) if a.faithfulness_score.nunique() > 1 else float("nan")
    ar = a[a.relevance_score.notna()]
    out["pearson_relevance_vs_gold_f1"] = float(ar.relevance_score.corr(ar.gold_f1)) if len(ar) > 2 and ar.relevance_score.nunique() > 1 else float("nan")
    # does the judge catch the hallucinations? (answers given to unanswerable questions)
    hall = a[a.is_unanswerable]
    out["n_hallucinated_answers"] = len(hall)
    out["hallucinations_flagged_by_judge"] = int((hall.faithfulness_score < 1.0).sum()) if len(hall) else 0
    out["judge_accuracy_vs_gold_threshold"] = float(((a.faithfulness_score >= 0.5) == a.gold_correct).mean())
    return out


def _f(x, nd=3):
    return "n/a" if x != x else f"{x:.{nd}f}"


def render_analysis_b(quality: dict, judge: dict, agree: dict) -> str:
    L = ["### What the numbers say",
         f"* **Task quality.** On {quality['n_answerable']} answerable turns the pipeline answered correctly "
         f"(token-F1 >= 0.5) {_f(quality['correct_rate_on_answerable'])} of the time and abstained wrongly on "
         f"**{quality['false_abstention_rate_on_answerable']:.1%}**. On {quality['n_unanswerable']} unanswerable turns it "
         f"abstained correctly {_f(quality['abstention_recall'])} of the time (hallucination rate "
         f"{_f(quality['hallucination_rate_on_unanswerable'])})."]
    if "retrieval_covered_rate" in quality:
        L.append(f"* **Retrieval vs. generation.** The gold evidence was inside the retrieved chunks for "
                 f"{_f(quality['retrieval_covered_rate'])} of answerable turns. The model still abstained on "
                 f"{_f(quality['abstention_rate_when_evidence_retrieved'])} of those, versus "
                 f"{_f(quality['abstention_rate_when_evidence_missing'])} when the evidence was missing: "
                 "abstentions that persist with the evidence present are prompt / model failures, not retrieval failures.")
    L.append(f"* Yes/No questions are abstained on {_f(quality['yes_no_false_abstention_rate'])} of the time. "
             "Their answers are implied rather than quoted, which a 'strictly grounded' prompt discourages.")
    L += ["", "### Judge results",
          f"* Judge model: `{judge['judge_model']}`. Answered turns scored: {judge['n_answered']}; abstentions (not LLM-judged): {judge['n_abstained']}.",
          f"* **Faithfulness** (answered turns) = **{_f(judge['faithfulness_answered_only'])}**; "
          f"including abstentions as vacuously faithful = {_f(judge['faithfulness_overall_abstain_as_1'])}.",
          f"* **Answer relevance** (answered turns) = **{_f(judge['relevance_answered_only'])}**; "
          f"verdicts: {judge['relevance_distribution']}. Circular answers capped by the lexical check: {judge['circular_flagged']}.",
          f"* Judge parse failures: {judge['judge_parse_failures']}."]
    if len(agree) > 1:
        L += ["", "### Does the judge agree with gold labels?",
              f"* Mean faithfulness when the answer matches gold = {_f(agree.get('faithfulness_when_gold_correct'))} "
              f"vs {_f(agree.get('faithfulness_when_gold_wrong'))} when it does not.",
              f"* Pearson r (faithfulness vs gold F1) = {_f(agree.get('pearson_faithfulness_vs_gold_f1'))}; "
              f"(relevance vs gold F1) = {_f(agree.get('pearson_relevance_vs_gold_f1'))}.",
              f"* Hallucinated answers to unanswerable questions: {agree.get('n_hallucinated_answers', 0)}; "
              f"flagged by the faithfulness judge: {agree.get('hallucinations_flagged_by_judge', 0)}."]
    L += ["", "### Interpretation guide",
          "* Faithfulness and relevance are deliberately independent: a fluent, on-topic answer can be unfaithful "
          "(hallucination), and a faithful answer can be irrelevant. Faithfulness says nothing about whether the answer "
          "is *correct*: correct answers can be unfaithful if the retrieved chunks missed the evidence.",
          "* Where the judge and gold labels disagree, the judge is the weaker party: a small judge shares blind spots with "
          "a small generator, which is why a different judge model is recommended."]
    return "\n".join(L)


if __name__ == "__main__":
    with open("data/pipeline_b_outputs.json", "r", encoding="utf-8") as f:
        outputs = json.load(f)
    df = evaluate_pipeline_b(outputs)
    df.to_csv("data/part_b_judge_scores.csv", index=False)
    q, j, a = qa_quality_report(df), summarize_judge(df), judge_gold_agreement(df)
    print(json.dumps({"quality": q, "judge": j, "agreement": a}, indent=2, default=str))
    print(render_analysis_b(q, j, a))
