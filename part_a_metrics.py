"""
Task 2 - Part I: Rank-Aware Evaluation Metrics from Scratch (Member 2: Bikash)

Implements (pure Python, no metric libraries):
1. Recall@K (K = 1..10)
2. Mean Reciprocal Rank (MRR)
3. Mean Average Precision (MAP)

Plus the diagnostics needed for the written analysis:
  * strict vs. lenient relevance matching (the lenient mode reproduces the first submission),
  * answerable-only / extractable-only subsets (yes/no answers cannot be extracted),
  * no-answer flag precision / recall / F1 and a threshold sweep,
  * Recall@K marginal gains + knee detection (Critical Analysis 1),
  * rank-1 confidence calibration (ECE, Brier) and Low-Recall@1 / High-MRR cases (Critical Analysis 2).
"""
import json
import os
import re
import string
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_PUNCT = set(string.punctuation)


# --------------------------------------------------------------------------- #
# Text normalisation / relevance matching
# --------------------------------------------------------------------------- #
def normalize_answer(s: str) -> str:
    """Standard SQuAD/CoQA text normalization."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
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


def is_yes_no(record: dict) -> bool:
    """CoQA has many yes/no answers. A span extractor cannot output them."""
    return normalize_answer(record["ground_truth_answer"]) in {"yes", "no"}


def _contains_contiguous(haystack: list, needle: list) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def is_span_relevant(pred_span: str, record: dict, mode: str = "strict", f1_threshold: float = 0.5) -> bool:
    """
    Decide whether a candidate span matches the gold answer of an ANSWERABLE record.

    mode="strict"  (headline setting)
        match if  normalised span == gold,
               or token-F1(span, gold) >= f1_threshold,
               or the gold tokens appear contiguously inside a span that is at most
                  2*len(gold)+2 tokens long (so a whole-paragraph span can never match).
        The CoQA rationale sentence is NOT used as a target.

    mode="lenient" (reproduces the first submission)
        also accepts ANY character-level substring of the gold answer or of the CoQA
        rationale sentence. This inflates recall and is kept only for comparison.
    """
    if record["is_unanswerable"]:
        return False

    if mode == "lenient":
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

    gold = normalize_answer(record["ground_truth_answer"])
    pred = normalize_answer(pred_span)
    if not gold or not pred:
        return False
    if pred == gold:
        return True
    if token_f1(pred_span, record["ground_truth_answer"]) >= f1_threshold:
        return True
    pt, gt = pred.split(), gold.split()
    return _contains_contiguous(pt, gt) and len(pt) <= 2 * len(gt) + 2


# --------------------------------------------------------------------------- #
# Subsets
# --------------------------------------------------------------------------- #
SUBSETS = ("all", "answerable", "extractable")


def select_subset(predictions: list, subset: str) -> list:
    """
    all         every turn; an unanswerable turn counts as a hit when the no-answer flag fires
                (the protocol of the first submission)
    answerable  only turns that have a gold answer
    extractable answerable turns whose gold answer is not yes/no (a span extractor can reach them)
    """
    if subset == "all":
        return predictions
    if subset == "answerable":
        return [r for r in predictions if not r["is_unanswerable"]]
    if subset == "extractable":
        return [r for r in predictions if not r["is_unanswerable"] and not is_yes_no(r)]
    raise ValueError(f"unknown subset {subset!r}; use one of {SUBSETS}")


def relevance_flags(rec: dict, max_k: int = 10, mode: str = "strict") -> list:
    return [1 if is_span_relevant(s["span"], rec, mode) else 0 for s in rec.get("top_k_spans", [])[:max_k]]


def first_relevant_rank(rec: dict, max_k: int = 10, mode: str = "strict"):
    """1-based rank of the first relevant span, or None."""
    for i, flag in enumerate(relevance_flags(rec, max_k, mode), start=1):
        if flag:
            return i
    return None


def _unanswerable_credit(rec: dict) -> bool:
    return bool(rec["is_unanswerable"] and rec.get("no_answer_flag", False))


# --------------------------------------------------------------------------- #
# The three required metrics (from scratch)
# --------------------------------------------------------------------------- #
def compute_recall_at_k(predictions: list, k: int, mode: str = "strict", subset: str = "extractable") -> float:
    """
    Recall@K = (# questions with a relevant span in the Top-K) / (# questions).
    With one gold answer per question this equals Hit-Rate@K.
    """
    recs = select_subset(predictions, subset)
    if not recs:
        return 0.0
    hits = 0
    for rec in recs:
        if rec["is_unanswerable"]:
            hits += int(_unanswerable_credit(rec))
        else:
            rank = first_relevant_rank(rec, k, mode)
            hits += int(rank is not None)
    return hits / len(recs)


def compute_mrr(predictions: list, max_k: int = 10, mode: str = "strict", subset: str = "extractable") -> float:
    """MRR = (1/|Q|) * sum_i 1/rank_i   (1/rank_i = 0 when no relevant span is in the Top-K)."""
    recs = select_subset(predictions, subset)
    if not recs:
        return 0.0
    total = 0.0
    for rec in recs:
        if rec["is_unanswerable"]:
            total += 1.0 if _unanswerable_credit(rec) else 0.0
            continue
        rank = first_relevant_rank(rec, max_k, mode)
        if rank is not None:
            total += 1.0 / rank
    return total / len(recs)


def compute_map(predictions: list, max_k: int = 10, mode: str = "strict", subset: str = "extractable") -> float:
    """
    AP_i = (1 / R_i) * sum_{k=1..K} Precision@k * rel_k,   MAP = mean_i AP_i
    R_i is the number of relevant spans inside the Top-K list. It is 0 when none is found, giving AP_i = 0.
    CoQA has a single gold answer, so several relevant spans only occur when overlapping
    variants of it are both in the list (e.g. "Asta" and "Asta's papa").
    """
    recs = select_subset(predictions, subset)
    if not recs:
        return 0.0
    total = 0.0
    for rec in recs:
        if rec["is_unanswerable"]:
            total += 1.0 if _unanswerable_credit(rec) else 0.0
            continue
        flags = relevance_flags(rec, max_k, mode)
        n_rel = sum(flags)
        if n_rel == 0:
            continue
        seen, prec_sum = 0, 0.0
        for idx, f in enumerate(flags, start=1):
            if f:
                seen += 1
                prec_sum += seen / idx
        total += prec_sum / n_rel
    return total / len(recs)


# --------------------------------------------------------------------------- #
# Critical Analysis 1: diminishing returns
# --------------------------------------------------------------------------- #
def marginal_gains(recalls: dict) -> dict:
    ks = sorted(recalls)
    return {k: recalls[k] - recalls[k - 1] for k in ks if k - 1 in recalls}


def find_knee(recalls: dict, gain_threshold: float = 0.02, fraction: float = 0.9) -> dict:
    """
    knee_gain      smallest K such that adding the (K+1)-th candidate gains < gain_threshold
    knee_fraction  smallest K that already reaches `fraction` of Recall@10
    """
    gains = marginal_gains(recalls)
    ks = sorted(recalls)
    knee_gain = next((k for k in ks if gains.get(k + 1, 0.0) < gain_threshold and k + 1 in gains), ks[-1])
    final = recalls[ks[-1]]
    knee_frac = next((k for k in ks if final > 0 and recalls[k] >= fraction * final), ks[-1])
    return {"knee_gain": knee_gain, "knee_fraction": knee_frac,
            "gain_threshold": gain_threshold, "fraction": fraction}


# --------------------------------------------------------------------------- #
# Critical Analysis 2: confidence calibration and discrepancy cases
# --------------------------------------------------------------------------- #
def rank1_calibration(predictions: list, mode: str = "strict", subset: str = "extractable", n_bins: int = 10) -> dict:
    """Compare the confidence of the rank-1 span with whether it is actually correct."""
    recs = [r for r in select_subset(predictions, subset) if not r["is_unanswerable"] and r.get("top_k_spans")]
    if not recs:
        return {"n": 0}
    pts = []
    for r in recs:
        top = r["top_k_spans"][0]
        pts.append((float(top["confidence"]), 1 if is_span_relevant(top["span"], r, mode) else 0))
    n = len(pts)
    acc = sum(c for _, c in pts) / n
    mean_conf = sum(p for p, _ in pts) / n
    right = [p for p, c in pts if c]
    wrong = [p for p, c in pts if not c]
    brier = sum((p - c) ** 2 for p, c in pts) / n
    bins, ece = [], 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [(p, c) for p, c in pts if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not members:
            continue
        bin_conf = sum(p for p, _ in members) / len(members)
        bin_acc = sum(c for _, c in members) / len(members)
        ece += len(members) / n * abs(bin_conf - bin_acc)
        bins.append({"range": f"{lo:.1f}-{hi:.1f}", "n": len(members),
                     "mean_conf": round(bin_conf, 4), "accuracy": round(bin_acc, 4)})
    return {
        "n": n, "rank1_accuracy": acc, "mean_confidence": mean_conf,
        "mean_conf_when_correct": sum(right) / len(right) if right else float("nan"),
        "mean_conf_when_wrong": sum(wrong) / len(wrong) if wrong else float("nan"),
        "ece": ece, "brier": brier, "bins": bins,
    }


def find_low_recall1_high_mrr_cases(predictions: list, max_k: int = 10, min_rr: float = 1 / 3,
                                    mode: str = "strict", subset: str = "extractable") -> list:
    """
    Turns where Recall@1 = 0 but the gold answer is still found at rank r with 1/r >= min_rr
    (default: rank 2 or 3), so the reciprocal rank stays high.
    """
    cases = []
    for rec in select_subset(predictions, subset):
        if rec["is_unanswerable"] or not rec.get("top_k_spans"):
            continue
        rank = first_relevant_rank(rec, max_k, mode)
        if rank is None or rank == 1 or (1.0 / rank) < min_rr - 1e-9:
            continue
        spans = rec["top_k_spans"]
        r1, gold = spans[0], spans[rank - 1]
        n1, ng = normalize_answer(r1["span"]), normalize_answer(gold["span"])
        cases.append({
            "story_id": rec["story_id"], "turn_id": rec["turn_id"], "question": rec["question"],
            "ground_truth": rec["ground_truth_answer"],
            "rank_1_pred": r1["span"], "rank_1_conf": r1["confidence"],
            "gold_found_at_rank": rank, "gold_span": gold["span"], "gold_conf": gold["confidence"],
            "reciprocal_rank": round(1.0 / rank, 4),
            "conf_gap": round(r1["confidence"] - gold["confidence"], 4),
            "spans_overlap": bool(n1 and ng and (n1 in ng or ng in n1)),
            "no_answer_prob": rec.get("no_answer_prob"),
        })
    return cases


def high_confidence_errors(predictions: list, min_conf: float = 0.6, mode: str = "strict",
                           subset: str = "extractable") -> list:
    """Rank-1 spans that are wrong although the model is confident: the real calibration failures."""
    out = []
    for rec in select_subset(predictions, subset):
        if rec["is_unanswerable"] or not rec.get("top_k_spans"):
            continue
        top = rec["top_k_spans"][0]
        if top["confidence"] >= min_conf and not is_span_relevant(top["span"], rec, mode):
            out.append({"story_id": rec["story_id"], "turn_id": rec["turn_id"], "question": rec["question"],
                        "ground_truth": rec["ground_truth_answer"], "rank_1_pred": top["span"],
                        "rank_1_conf": top["confidence"]})
    return out


# --------------------------------------------------------------------------- #
# No-answer flag quality (the assignment's "key challenge")
# --------------------------------------------------------------------------- #
def no_answer_metrics(predictions: list, threshold: float = None) -> dict:
    """
    Treats 'unanswerable' as the positive class.
    threshold=None uses the stored `no_answer_flag`; otherwise flags `no_answer_prob >= threshold`.
    """
    tp = fp = fn = tn = 0
    for r in predictions:
        flag = r["no_answer_flag"] if threshold is None else (r["no_answer_prob"] >= threshold)
        gold = r["is_unanswerable"]
        if gold and flag:
            tp += 1
        elif gold and not flag:
            fn += 1
        elif not gold and flag:
            fp += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = tp + fp + fn + tn
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / n if n else 0.0,
            "false_flag_rate_on_answerable": fp / (fp + tn) if fp + tn else 0.0}


def sweep_no_answer_threshold(predictions: list, thresholds=None) -> list:
    thresholds = thresholds or [round(0.05 * i, 2) for i in range(1, 20)]
    return [no_answer_metrics(predictions, t) for t in thresholds]


# --------------------------------------------------------------------------- #
# One-call evaluation + plot + automatic analysis text
# --------------------------------------------------------------------------- #
CONFIGS = [  # (label, mode, subset)
    ("STRICT / extractable (headline)", "strict", "extractable"),
    ("STRICT / answerable", "strict", "answerable"),
    ("STRICT / all turns (unanswerable credited)", "strict", "all"),
    ("LENIENT / all turns (first submission)", "lenient", "all"),
]


def evaluate_all(predictions: list, max_k: int = 10) -> dict:
    report = {"n_turns": len(predictions), "configs": {}}
    for label, mode, subset in CONFIGS:
        recalls = {k: compute_recall_at_k(predictions, k, mode, subset) for k in range(1, max_k + 1)}
        report["configs"][label] = {
            "mode": mode, "subset": subset, "n": len(select_subset(predictions, subset)),
            "recall_at_k": recalls,
            "mrr": compute_mrr(predictions, max_k, mode, subset),
            "map": compute_map(predictions, max_k, mode, subset),
        }
    head = report["configs"][CONFIGS[0][0]]
    report["headline"] = head
    report["gains"] = marginal_gains(head["recall_at_k"])
    report["knee"] = find_knee(head["recall_at_k"])
    report["calibration"] = rank1_calibration(predictions)
    report["no_answer"] = no_answer_metrics(predictions)
    report["no_answer_sweep"] = sweep_no_answer_threshold(predictions)
    report["n_unanswerable"] = sum(r["is_unanswerable"] for r in predictions)
    report["n_yes_no"] = sum((not r["is_unanswerable"]) and is_yes_no(r) for r in predictions)
    return report


def plot_recall_at_k(recall_dict: dict, save_path: str = "recall_at_k_plot.png", extra_series: dict = None):
    """Line plot of Recall@K for K = 1..10. `extra_series` = {label: {k: recall}} for comparison curves."""
    ks = sorted(recall_dict)
    scores = [recall_dict[k] for k in ks]
    plt.figure(figsize=(8.5, 4.8))
    plt.plot(ks, scores, marker="o", linewidth=2.4, color="#1f77b4", label="Recall@K (strict, extractable)")
    for k, val in zip(ks, scores):
        plt.annotate(f"{val:.3f}", (k, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    for (label, series), style in zip((extra_series or {}).items(), ["--", ":"]):
        plt.plot(sorted(series), [series[k] for k in sorted(series)], style, marker="s", markersize=4,
                 linewidth=1.5, label=label)
    plt.title("Pipeline A (Extractive QA): Recall@K vs. Candidate Pool Size K (1 to 10)", fontsize=12, fontweight="bold")
    plt.xlabel("K (Number of Top Ranked Candidate Spans)", fontsize=10.5)
    plt.ylabel("Recall@K", fontsize=10.5)
    plt.xticks(ks)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.55)
    plt.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Part A Metrics] Saved Recall@K plot -> {save_path}")


def show_examples(predictions: list, n_answerable: int = 3, n_unanswerable: int = 2, top_n: int = 5) -> None:
    """Print Top-K ranked candidates with confidence scores plus the no-answer flag (a required deliverable)."""
    ans = [r for r in predictions if not r["is_unanswerable"]][:n_answerable]
    unans = [r for r in predictions if r["is_unanswerable"]][:n_unanswerable]
    flagged = [r for r in predictions if r["no_answer_flag"]][:1]
    for rec in ans + unans + flagged:
        print("=" * 90)
        print(f"Story {rec['story_id']} | Turn {rec['turn_id']} | gold unanswerable = {rec['is_unanswerable']}")
        print(f"Question     : {rec['question']}")
        print(f"Ground truth : {rec['ground_truth_answer']}")
        print(f"NO-ANSWER FLAG = {rec['no_answer_flag']}  (P(no answer) = {rec['no_answer_prob']:.4f})")
        for s in rec["top_k_spans"][:top_n]:
            print(f"   #{s['rank']:<2} conf={s['confidence']:.4f}  logit={s['raw_logit']:>7.2f}  | {s['span']}")


def _fmt(x, nd=3):
    return "n/a" if x != x else f"{x:.{nd}f}"


def print_report(report: dict) -> None:
    print("=== Pipeline A Rank-Aware Evaluation ===")
    print(f"Turns: {report['n_turns']} | unanswerable: {report['n_unanswerable']} | yes/no (not extractable): {report['n_yes_no']}")
    for label, cfg in report["configs"].items():
        print(f"\n[{label}]  n={cfg['n']}")
        print("  Recall@K : " + "  ".join(f"@{k}={v:.3f}" for k, v in cfg["recall_at_k"].items()))
        print(f"  MRR@10 = {cfg['mrr']:.4f}   MAP@10 = {cfg['map']:.4f}")
    print("\nMarginal gain of Recall@K (strict, extractable): " +
          "  ".join(f"{k - 1}->{k}: {g:+.3f}" for k, g in report["gains"].items()))
    kn = report["knee"]
    print(f"Knee: gain < {kn['gain_threshold']:.2f} first holds after K={kn['knee_gain']}; "
          f"{int(kn['fraction'] * 100)}% of Recall@10 reached at K={kn['knee_fraction']}")
    na = report["no_answer"]
    print(f"\nNo-answer flag: precision={na['precision']:.3f} recall={na['recall']:.3f} f1={na['f1']:.3f} "
          f"(TP={na['tp']} FP={na['fp']} FN={na['fn']} TN={na['tn']}); "
          f"false-flag rate on answerable turns={na['false_flag_rate_on_answerable']:.3f}")
    cal = report["calibration"]
    if cal.get("n"):
        print(f"Rank-1 calibration: accuracy={cal['rank1_accuracy']:.3f} mean conf={cal['mean_confidence']:.3f} "
              f"conf|correct={_fmt(cal['mean_conf_when_correct'])} conf|wrong={_fmt(cal['mean_conf_when_wrong'])} "
              f"ECE={cal['ece']:.3f} Brier={cal['brier']:.3f}")


def render_analysis(report: dict, cases: list, hi_conf_errors: list) -> str:
    """Markdown analysis whose numbers come from the run itself."""
    h = report["headline"]
    rc = h["recall_at_k"]
    gains, kn, cal = report["gains"], report["knee"], report["calibration"]
    k_star = kn["knee_gain"]
    late_gain = rc[10] - rc[k_star]
    lenient = report["configs"][CONFIGS[3][0]]["recall_at_k"]
    lines = ["### Critical Analysis 1 - Diminishing returns",
             f"* Recall@1 = **{rc[1]:.3f}**, Recall@3 = **{rc[3]:.3f}**, Recall@10 = **{rc[10]:.3f}** "
             f"(strict matching, {h['n']} extractable turns).",
             f"* The biggest single gain is K=1->2 (**{gains[2]:+.3f}**). The marginal gain first drops below "
             f"{kn['gain_threshold']:.2f} after **K = {k_star}**, and **K = {kn['knee_fraction']}** already reaches "
             f"{int(kn['fraction'] * 100)}% of Recall@10.",
             f"* Everything beyond K={k_star} adds only **{late_gain:+.3f}** in total (K={k_star}->10)"
             + (", so a larger pool mostly adds near-duplicate / overlapping spans (deduplication only removes identical "
                "strings) and verification cost rather than new answers." if late_gain < 0.10 else
                ", which is still material, so the curve has not fully plateaued by K=10."),
             f"* Under the lenient first-submission matching Recall@10 would read {lenient[10]:.3f}"
             + (" - the difference is matching leniency, not model quality." if lenient[10] - rc[10] > 0.03
                else " - similar to the strict value, so the conclusion does not depend on the matching rule."),
             "",
             "### Critical Analysis 2 - Low Recall@1 but high MRR"]
    r1, mrr = rc[1], h["mrr"]
    lines.append(f"* Recall@1 = {r1:.3f} but MRR = {mrr:.3f}. The gap is the credit given to gold answers that sit at rank 2-3.")
    if cases:
        n_ans = h["n"]
        confs = sorted(c["rank_1_conf"] for c in cases)
        gconfs = sorted(c["gold_conf"] for c in cases)
        med = lambda v: v[len(v) // 2]
        ov = sum(c["spans_overlap"] for c in cases) / len(cases)
        lines += [f"* **{len(cases)}** turns ({len(cases) / n_ans:.1%} of extractable turns) have Recall@1=0 and RR>=0.33. "
                  f"Median confidence of the wrong rank-1 span = **{med(confs):.3f}**, of the gold span = **{med(gconfs):.3f}**."]
        if ov >= 0.30:
            lines.append(f"* In **{ov:.0%}** of them the wrong rank-1 span and the gold span overlap textually "
                         "(e.g. `Asta` vs `Asta's papa`): the model found the right region but not the right boundary. "
                         "The softmax splits probability mass between near-duplicate spans, so top-1 confidence is "
                         "diluted even when the region is right.")
        else:
            lines.append(f"* Only **{ov:.0%}** of them overlap textually, so most are real entity / coreference mistakes "
                         "(a different mention won) rather than boundary noise.")
    else:
        lines.append("* No such cases were found in this run.")
    if cal.get("n"):
        direction = "over-confident" if cal["mean_confidence"] > cal["rank1_accuracy"] else "under-confident"
        lines += [f"* Rank-1 calibration: mean confidence {cal['mean_confidence']:.3f} vs accuracy {cal['rank1_accuracy']:.3f} "
                  f"-> **{direction}** overall; ECE = **{cal['ece']:.3f}**, Brier = {cal['brier']:.3f}. "
                  f"Mean confidence is {_fmt(cal['mean_conf_when_correct'])} when rank-1 is right and "
                  f"{_fmt(cal['mean_conf_when_wrong'])} when it is wrong."]
        gap = cal["mean_conf_when_correct"] - cal["mean_conf_when_wrong"]
        lines.append("* Confidence separates right from wrong answers "
                     + ("**only weakly** (gap < 0.10), so it is a poor trigger for abstention." if gap < 0.10 else
                        f"**moderately** (gap {gap:.2f}), but ECE shows the absolute values should not be read as probabilities."))
    if hi_conf_errors:
        ex = hi_conf_errors[0]
        lines.append(f"* **{len(hi_conf_errors)}** rank-1 errors have confidence >= 0.6, e.g. Q: *{ex['question']}* -> "
                     f"`{ex['rank_1_pred']}` (conf {ex['rank_1_conf']:.2f}, gold: {ex['ground_truth']}). "
                     "These are genuine miscalibration: a coreference or wrong-entity mistake delivered with high confidence.")
    na = report["no_answer"]
    lines += ["", "### No-answer flag",
              f"* With {report['n_unanswerable']} unanswerable turns the flag has precision {na['precision']:.2f}, "
              f"recall {na['recall']:.2f} and fires on {na['false_flag_rate_on_answerable']:.1%} of answerable turns. "
              "With so few positives treat these numbers as indicative only."]
    return "\n".join(lines)


if __name__ == "__main__":
    with open("data/pipeline_a_predictions.json", "r", encoding="utf-8") as f:
        preds = json.load(f)
    rep = evaluate_all(preds)
    print_report(rep)
    plot_recall_at_k(
        rep["headline"]["recall_at_k"], "recall_at_k_plot.png",
        extra_series={"lenient matching (first submission)": rep["configs"][CONFIGS[3][0]]["recall_at_k"]},
    )
    cases = find_low_recall1_high_mrr_cases(preds)
    hce = high_confidence_errors(preds)
    print(f"Isolated {len(cases)} Low-Recall@1 / High-MRR cases; {len(hce)} high-confidence rank-1 errors.")
    os.makedirs("data", exist_ok=True)
    with open("data/part_a_results.json", "w", encoding="utf-8") as f:
        json.dump({"report": rep, "low_r1_high_mrr_cases": cases, "high_conf_errors": hce}, f, indent=2, default=str)
    print(render_analysis(rep, cases, hce))
