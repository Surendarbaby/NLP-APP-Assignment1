"""
Pipeline A: Extractive QA System (Member 1: Bhuvesh)
Uses an Encoder-based Transformer (deepset/roberta-base-squad2) to produce:
1. Ranked Top-K candidate spans (K=1..10) with confidence scores (softmax over the Top-K span logits + the null logit;
   these are relative scores, NOT calibrated probabilities - see the ECE analysis in part_a_metrics.py).
2. Explicit 'no_answer_flag' when the null/no-answer score exceeds the threshold.
"""
import json
import math
import os
import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer


class ExtractiveQAPipeline:
    def __init__(self, model_name: str = "deepset/roberta-base-squad2", device: str = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Pipeline A] Loading {model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _format_conversational_query(history: list, question: str) -> str:
        if not history:
            return question
        hist_prefix = " ".join([f"{h['question']} {h['answer']}" for h in history])
        return f"{hist_prefix} | {question}"

    def predict_top_k(
        self,
        context: str,
        question: str,
        history: list = None,
        top_k: int = 10,
        max_answer_len: int = 35,
        no_answer_threshold: float = 0.45,
    ) -> dict:
        query = self._format_conversational_query(history or [], question)
        inputs = self.tokenizer(
            query,
            context,
            max_length=512,
            truncation="only_second",
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mapping = inputs.pop("offset_mapping")[0].tolist()
        sequence_ids = inputs.sequence_ids(0)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            start_logits = outputs.start_logits[0].cpu().numpy()
            end_logits = outputs.end_logits[0].cpu().numpy()

        # CLS / index 0 represents the null (no-answer) logit in SQuAD2-trained encoders
        null_score = float(start_logits[0] + end_logits[0])

        # Identify valid context token indices (sequence_id == 1)
        context_indices = [i for i, seq_id in enumerate(sequence_ids) if seq_id == 1]
        if not context_indices:
            return {
                "no_answer_flag": True,
                "no_answer_prob": 1.0,
                "top_k_spans": [],
            }

        ctx_start, ctx_end = context_indices[0], context_indices[-1]
        candidate_spans = []

        # Score valid (start, end) spans inside the passage
        start_top = np.argsort(start_logits[ctx_start : ctx_end + 1])[-20:] + ctx_start
        end_top = np.argsort(end_logits[ctx_start : ctx_end + 1])[-20:] + ctx_start

        for s_idx in start_top:
            for e_idx in end_top:
                if e_idx < s_idx or (e_idx - s_idx + 1) > max_answer_len:
                    continue
                char_start, char_end = offset_mapping[s_idx][0], offset_mapping[e_idx][1]
                if char_end <= char_start:
                    continue
                span_text = context[char_start:char_end].strip()
                if not span_text:
                    continue
                score = float(start_logits[s_idx] + end_logits[e_idx])
                candidate_spans.append((score, span_text, char_start, char_end))

        # Deduplicate identical normalized span strings keeping highest logit score
        best_by_text = {}
        for score, span_text, cs, ce in sorted(candidate_spans, key=lambda x: x[0], reverse=True):
            norm = " ".join(span_text.lower().split())
            if norm not in best_by_text:
                best_by_text[norm] = (score, span_text, cs, ce)

        deduped = list(best_by_text.values())[:top_k]

        # Softmax over Top-K spans + null score. Probability mass is shared between overlapping spans,
        # so these are relative confidences, not calibrated probabilities.
        all_logits = np.array([x[0] for x in deduped] + [null_score], dtype=np.float64)
        all_logits -= np.max(all_logits)
        probs = np.exp(all_logits) / np.sum(np.exp(all_logits))

        no_answer_prob = float(probs[-1])
        no_answer_flag = bool(no_answer_prob >= no_answer_threshold)

        ranked_list = []
        for rank_idx, (raw_score, span_text, cs, ce) in enumerate(deduped, start=1):
            ranked_list.append({
                "rank": rank_idx,
                "span": span_text,
                "confidence": round(float(probs[rank_idx - 1]), 4),
                "raw_logit": round(raw_score, 4),
                "char_start": cs,
                "char_end": ce,
            })

        return {
            "no_answer_flag": no_answer_flag,
            "no_answer_prob": round(no_answer_prob, 4),
            "top_k_spans": ranked_list,
        }


def run_pipeline_a(records: list, model_name: str = "deepset/roberta-base-squad2", top_k: int = 10) -> list:
    qa = ExtractiveQAPipeline(model_name=model_name)
    results = []
    for rec in records:
        pred = qa.predict_top_k(
            context=rec["context"],
            question=rec["question"],
            history=rec["history"],
            top_k=top_k,
        )
        results.append({
            "story_id": rec["story_id"],
            "turn_id": rec["turn_id"],
            "source": rec["source"],
            "question": rec["question"],
            "ground_truth_answer": rec["ground_truth_answer"],
            "evidence_span": rec["evidence_span"],
            "is_unanswerable": rec["is_unanswerable"],
            "no_answer_flag": pred["no_answer_flag"],
            "no_answer_prob": pred["no_answer_prob"],
            "top_k_spans": pred["top_k_spans"],
        })
    return results


if __name__ == "__main__":
    with open("data/coqa_eval_turns.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    preds = run_pipeline_a(records, top_k=10)
    with open("data/pipeline_a_predictions.json", "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=2)
    print(f"Saved Pipeline A Top-10 predictions for {len(preds)} turns -> data/pipeline_a_predictions.json")