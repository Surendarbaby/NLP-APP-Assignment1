# Conversational QA & LLM-as-a-Judge Evaluation

## Group & Member Contribution Table

| Member | BITS ID | Role | Key Contributions & Deliverables |
|---|---|---|---|
| Bhuvesh | `<BITS_ID>` | Data Prep & Extractive QA (Pipeline A) | CoQA preprocessing, BITS Prayogshala setup, RoBERTa/BERT extractive QA Top-K spans |
| Bikash | `<BITS_ID>` | Rank-Aware Metrics & Analysis (Part A Eval) | Scratch Recall@K, MRR, MAP functions, Recall@K (K=1..10) plot, Critical Analyses 1 & 2 |
| Sanam | `<BITS_ID>` | Generative / RAG QA (Pipeline B) | Local LLM setup (Ollama/LM Studio), grounded RAG prompting, answerable/unanswerable logs |
| Surendar | `2025aa05428` | LLM-as-a-Judge Eval (Part B Eval) & Packaging | LLM-as-a-Judge Faithfulness & Answer Relevance eval, score breakdown, final `<GroupNumber>.zip` |

## Quick Test Instructions (Member 4)

1. Ensure Ollama (or LM Studio) is running locally with `llama3` pulled:
   ```bash
   ollama pull llama3
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the standalone smoke test on sample records:
   ```bash
   python part_b_judge_eval.py
   ```
4. Replace `sample_pipeline_b_outputs.json` with Sanam's full Pipeline B output JSON, execute `Part_B_Generative_RAG_Eval.ipynb`, add Bhuvesh and Sanam's screenshots to `screenshots/`, fill in remaining BITS IDs, and run `python package_submission.py --group <GroupNumber>`.
