import argparse
import os
import zipfile


def build_submission_zip(group_number: str):
    output_zip = f"{group_number}.zip"
    include_items = [
        "README.md",
        "part_b_judge_eval.py",
        "Part_B_Generative_RAG_Eval.ipynb",
        "Part_A_Extractive_QA.ipynb",
        "judge_evaluation_results.csv",
        "requirements.txt",
        "screenshots",
    ]
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in include_items:
            if os.path.isfile(item):
                zf.write(item, arcname=item)
                print(f"Added file: {item}")
            elif os.path.isdir(item):
                for root, _, files in os.walk(item):
                    for file in files:
                        full_path = os.path.join(root, file)
                        zf.write(full_path, arcname=full_path)
                        print(f"Added file: {full_path}")
            else:
                print(f"Skipped missing optional item: {item}")
    print(f"Created submission archive: {output_zip}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package final group submission zip.")
    parser.add_argument("--group", required=True, help="Your assigned group number (e.g., Group_01)")
    args = parser.parse_args()
    build_submission_zip(args.group)
