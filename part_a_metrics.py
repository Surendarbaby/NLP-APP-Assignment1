"""
Task 2 - Part I: Rank-Aware Evaluation Metrics from Scratch (Member 2: Bikash)
Implements:
1. Recall@K (K = 1..10)
2. Mean Reciprocal Rank (MRR)
3. Mean Average Precision (MAP)
Plus Recall@K plotting and diagnostic extraction for Critical Analysis 1 & 2.
"""
import json
import re
import string
import matplotlib.pyplot as plt


def normalize_answer(s: str) -> str:
    """Standard SQuAD/CoQA text normalization."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = set(pred_toks) & set(gold_toks)
    num_same = sum(min(pred_toks.count(w), gold_toks.count(w)) for w in common)
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2 * prec * rec / (prec + rec)


def is_span_relevant(pred_span: str, record: dict, f1_threshold: float = 0.5) -> bool:
    """
    Determines whether a candidate span matches either the free-form ground truth
    answer or the CoQA highlighted evidence span (token F1 >= threshold or substring match).
    """
    targets = [record["ground_truth_answer"]]
    if record.get("evidence_span"):
        targets.append(record["evidence_span"])

    norm_pred = normalize_answer(pred_span)
    if not norm_pred:
        return False

    for tgt in targets:
        norm_tgt = normalize_answer(tgt)
        if not norm_tgt or norm_tgt == "unanswerable":
            continue
        if norm_pred == norm_tgt or norm_tgt in norm_pred or norm_pred in norm_tgt:
            return True
        if token_f1(pred_span, tgt) >= f1_threshold:
            return True
    return False


def compute_recall_at_k(predictions: list, k: int) -> float:
    """
    Recall@K implemented from scratch.
    For unanswerable questions: hit = 1 if no_answer_flag is True.
    For answerable questions: hit = 1 if at least one relevant span appears in Top-K.
    """
    if not predictions:
        return 0.0
    hits = 0
    for rec in predictions:
        if rec["is_unanswerable"]:
            if rec.get("no_answer_flag", False):
                hits += 1
        else:
            top_spans = rec.get("top_k_spans", [])[:k]
            if any(is_span_relevant(s["span"], rec) for s in top_spans):
                hits += 1
    return hits / len(predictions)


def compute_mrr(predictions: list, max_k: int = 10) -> float:
    """
    Mean Reciprocal Rank (MRR) implemented from scratch:
    MRR = (1 / |Q|) * sum_{i=1}^{|Q|} (1 / rank_i)
    """
    if not predictions:
        return 0.0
    rr_total = 0.0
    for rec in predictions:
        if rec["is_unanswerable"]:
            if rec.get("no_answer_flag", False):
                rr_total += 1.0
            continue
        for rank_idx, s in enumerate(rec.get("top_k_spans", [])[:max_k], start=1):
            if is_span_relevant(s["span"], rec):
                rr_total += 1.0 / rank_idx
                break
    return rr_total / len(predictions)


def compute_map(predictions: list, max_k: int = 10) -> float:
    """
    Mean Average Precision (MAP) implemented from scratch:
    AP_i = (1 / R_i) * sum_{k=1}^{K} (Precision@k * rel_k)
    MAP  = (1 / |Q|) * sum_{i=1}^{|Q|} AP_i
    """
    if not predictions:
        return 0.0
    ap_total = 0.0
    for rec in predictions:
        if rec["is_unanswerable"]:
            if rec.get("no_answer_flag", False):
                ap_total += 1.0
            continue
        spans = rec.get("top_k_spans", [])[:max_k]
        rel_flags = [1 if is_span_relevant(s["span"], rec) else 0 for s in spans]
        total_relevant = sum(rel_flags)
        if total_relevant == 0:
            continue
        cum_rel = 0
        prec_sum = 0.0
        for idx, is_rel in enumerate(rel_flags, start=1):
            if is_rel:
                cum_rel += 1
                prec_sum += cum_rel / idx
        ap_total += prec_sum / total_relevant
    return ap_total / len(predictions)


def find_low_recall1_high_mrr_cases(predictions: list, max_k: int = 10) -> list:
    """
    Isolates cases for Critical Analysis 2 where Rank 1 misses (Recall@1 = 0),
    but the correct answer appears at Rank 2 or Rank 3 (Reciprocal Rank = 0.50 or 0.33).
    """
    discrepancy_cases = []
    for rec in predictions:
        if rec["is_unanswerable"]:
            continue
        spans = rec.get("top_k_spans", [])[:max_k]
        if not spans:
            continue
        rank1_hit = is_span_relevant(spans[0]["span"], rec)
        if not rank1_hit:
            for rank_idx, s in enumerate(spans[1:], start=2):
                if is_span_relevant(s["span"], rec):
                    discrepancy_cases.append({
                        "story_id": rec["story_id"],
                        "turn_id": rec["turn_id"],
                        "question": rec["question"],
                        "ground_truth": rec["ground_truth_answer"],
                        "rank_1_pred": spans[0]["span"],
                        "rank_1_conf": spans[0]["confidence"],
                        "gold_found_at_rank": rank_idx,
                        "gold_span": s["span"],
                        "gold_conf": s["confidence"],
                        "reciprocal_rank": round(1.0 / rank_idx, 4),
                    })
                    break
    return discrepancy_cases


def plot_recall_at_k(recall_dict: dict, save_path: str = "recall_at_k_plot.png"):
    ks = list(recall_dict.keys())
    scores = [recall_dict[k] for k in ks]

    plt.figure(figsize=(8.5, 4.8))
    plt.plot(ks, scores, marker="o", linewidth=2.2, color="#1f77b4", label="Recall@K")
    for k, val in zip(ks, scores):
        plt.annotate(f"{val:.3f}", (k, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    plt.title("Pipeline A (Extractive QA): Recall@K vs. Candidate Pool Size K (1 to 10)", fontsize=12, fontweight="bold")
    plt.xlabel("K (Number of Top Ranked Candidate Spans)", fontsize=10.5)
    plt.ylabel("Recall@K", fontsize=10.5)
    plt.xticks(ks)
    plt.ylim(0, min(1.05, max(scores) + 0.12))
    plt.grid(True, linestyle="--", alpha=0.55)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"[Part A Metrics] Saved Recall@K plot -> {save_path}")


if __name__ == "__main__":
    with open("data/pipeline_a_predictions.json", "r", encoding="utf-8") as f:
        preds = json.load(f)

    recalls = {k: compute_recall_at_k(preds, k) for k in range(1, 11)}
    mrr = compute_mrr(preds, max_k=10)
    map_val = compute_map(preds, max_k=10)

    print("=== Pipeline A Rank-Aware Evaluation Results ===")
    for k, val in recalls.items():
        print(f"Recall@{k:<2}: {val:.4f}")
    print(f"MRR@10   : {mrr:.4f}")
    print(f"MAP@10   : {map_val:.4f}")

    plot_recall_at_k(recalls)
    cases = find_low_recall1_high_mrr_cases(preds)
    print(f"Isolated {len(cases)} Low-Recall@1 / High-MRR cases for Critical Analysis 2.")
