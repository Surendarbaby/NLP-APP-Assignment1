import argparse
import os
import zipfile


def package_group_submission(group_number: str):
    zip_filename = f"{group_number}.zip"
    core_files = [
        "README.md",
        "Part_A_Extractive_QA.ipynb",
        "Part_B_Generative_RAG_Eval.ipynb",
        "coqa_loader.py",
        "pipeline_a_extractive.py",
        "part_a_metrics.py",
        "pipeline_b_rag.py",
        "part_b_judge_eval.py",
        "requirements.txt",
    ]
    artifact_items = [
        "recall_at_k_plot.png",
        "data",
        "screenshots",
    ]

    for f in core_files:
        if not os.path.exists(f):
            print(f"[WARNING] Missing core deliverable: {f}")

    screenshots = [
        f for f in os.listdir("screenshots") if not f.startswith(".")
    ] if os.path.isdir("screenshots") else []
    if not screenshots:
        print("[WARNING] screenshots/ folder is empty! Add BITS Virtual Labs & test-case screenshots before submitting.")

    with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in core_files + artifact_items:
            if os.path.isfile(item):
                zf.write(item, arcname=item)
                print(f"Included: {item}")
            elif os.path.isdir(item):
                for root, _, files in os.walk(item):
                    for file in files:
                        if file == ".gitkeep":
                            continue
                        full_path = os.path.join(root, file)
                        zf.write(full_path, arcname=full_path)
                        print(f"Included: {full_path}")

    print(f"\nCreated final group submission archive: {zip_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build <GroupNumber>.zip for Advanced NLP Assignment.")
    parser.add_argument("--group", required=True, help="Exact group number (e.g., Group_01)")
    args = parser.parse_args()
    package_group_submission(args.group)
