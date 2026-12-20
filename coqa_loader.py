"""
Shared CoQA Data Loader (Member 1: Bhuvesh)
Loads stanfordnlp/coqa from Hugging Face, formats multi-turn conversational history,
and detects unanswerable turns (answer == 'unknown' or answer_start == -1).
"""
import json
import os
from datasets import load_dataset


def load_coqa_records(split: str = "validation", max_stories: int = 30, history_window: int = 2) -> list:
    """
    Loads stanfordnlp/coqa and flattens story conversations into turn-level records.
    In stanfordnlp/coqa, unanswerable questions have input_text == 'unknown' (case-insensitive)
    or answer_start == -1.
    """
    dataset = load_dataset("stanfordnlp/coqa", split=split)
    records = []

    for story_idx, row in enumerate(dataset):
        if max_stories is not None and story_idx >= max_stories:
            break

        source = row["source"]
        story = row["story"]
        questions = row["questions"]
        ans_texts = row["answers"]["input_text"]
        ans_starts = row["answers"]["answer_start"]
        ans_ends = row["answers"]["answer_end"]

        for turn_idx, (q, a_text, a_start, a_end) in enumerate(
            zip(questions, ans_texts, ans_starts, ans_ends)
        ):
            is_unanswerable = (a_text.strip().lower() == "unknown") or (a_start == -1)

            hist_start = max(0, turn_idx - history_window)
            history = [
                {"question": questions[h], "answer": ans_texts[h]}
                for h in range(hist_start, turn_idx)
            ]

            # Extract evidence span directly from story when available
            evidence_span = ""
            if not is_unanswerable and 0 <= a_start < a_end <= len(story):
                evidence_span = story[a_start:a_end].strip()

            records.append({
                "story_id": story_idx,
                "turn_id": turn_idx + 1,
                "source": source,
                "context": story,
                "history": history,
                "question": q,
                "ground_truth_answer": "Unanswerable" if is_unanswerable else a_text.strip(),
                "evidence_span": evidence_span,
                "answer_start": int(a_start),
                "answer_end": int(a_end),
                "is_unanswerable": bool(is_unanswerable),
            })

    return records


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    recs = load_coqa_records(split="validation", max_stories=30, history_window=2)
    with open("data/coqa_eval_turns.json", "w", encoding="utf-8") as f:
        json.dump(recs, f, indent=2)
    unans_count = sum(1 for r in recs if r["is_unanswerable"])
    print(f"Saved {len(recs)} CoQA turns ({unans_count} unanswerable) -> data/coqa_eval_turns.json")
