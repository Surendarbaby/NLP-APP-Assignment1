"""Build <GroupNumber>.zip for the Advanced NLP assignment and sanity-check it first.
Usage:  python package_submission.py --group Group96
"""
import argparse
import json
import os
import zipfile

CORE_FILES = [
    "README.md", "Part_A_Extractive_QA.ipynb", "Part_B_Generative_RAG_Eval.ipynb",
    "coqa_loader.py", "pipeline_a_extractive.py", "part_a_metrics.py",
    "local_llm_engine.py", "pipeline_b_rag.py", "part_b_judge_eval.py", "requirements.txt",
]
ARTIFACTS = ["recall_at_k_plot.png", "data", "screenshots"]
REQUIRED_RESULTS = [
    "data/pipeline_a_predictions.json", "data/part_a_results.json",
    "data/pipeline_b_outputs.json", "data/part_b_judge_scores.csv", "recall_at_k_plot.png",
]


def check(files):
    ok = True
    for f in files:
        if not os.path.exists(f):
            print(f"[MISSING] {f}")
            ok = False
    for nb in ("Part_A_Extractive_QA.ipynb", "Part_B_Generative_RAG_Eval.ipynb"):
        if not os.path.exists(nb):
            continue
        d = json.load(open(nb, encoding="utf-8"))
        text = "\n".join("".join(c["source"]) for c in d["cells"])
        for token in ("<BHUVESH_ID>", "<BIKASH_ID>", "<SANAM_ID>", "<GroupNumber>", "TODO"):
            if token in text:
                print(f"[PLACEHOLDER] {nb} still contains {token}")
                ok = False
        n_out = sum(1 for c in d["cells"] if c["cell_type"] == "code" and c.get("outputs"))
        n_code = sum(1 for c in d["cells"] if c["cell_type"] == "code")
        if n_out < n_code:
            print(f"[NOT RUN] {nb}: only {n_out}/{n_code} code cells have saved output. Run all cells and save.")
            ok = False
    shots = [f for f in os.listdir("screenshots") if not f.startswith(".")] if os.path.isdir("screenshots") else []
    if len(shots) < 3:
        print("[WARNING] fewer than 3 screenshots (need Virtual Lab usage + test cases with Unanswerable handling).")
        ok = False
    return ok


def package_group_submission(group_number: str):
    ok = check(CORE_FILES + REQUIRED_RESULTS)
    zip_filename = f"{group_number}.zip"
    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in CORE_FILES + ARTIFACTS:
            if os.path.isfile(item):
                zf.write(item, arcname=item)
            elif os.path.isdir(item):
                for root, _, files in os.walk(item):
                    for file in files:
                        if file != ".gitkeep":
                            zf.write(os.path.join(root, file))
    print(("\nAll checks passed. " if ok else "\nBuilt WITH WARNINGS above. ") + f"Created {zip_filename}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="Exact group number, e.g. Group96")
    package_group_submission(ap.parse_args().group)
