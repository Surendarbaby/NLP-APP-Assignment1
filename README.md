# Advanced NLP Assignment: Building and Evaluating Question Answering Systems

## Group Member Contribution Table

| NAME | ID | CONTRIBUTION |
|---|---|---|
| Bhuvesh | `2025aa05972` | **Data Prep & Extractive QA (Pipeline A):** Loaded `stanfordnlp/coqa` from Hugging Face, preprocessed multi-turn conversational history + passages + unanswerable flags, set up BITS Prayogshala Virtual Lab environment, implemented Encoder-based Extractive QA (`deepset/roberta-base-squad2`) outputting Top-K ranked spans with calibrated confidence scores and explicit `no_answer_flag`, and captured Virtual Lab screenshots. |
| Bikash | `2025aa05520` | **Rank-Aware Metrics & Critical Analysis (Part A Eval):** Implemented `Recall@K`, `MRR`, and `MAP` from scratch, generated the `Recall@K (K=1..10)` line plot, isolated low-Recall@1 / high-MRR discrepancy cases, and authored Critical Analysis 1 (diminishing returns) and Critical Analysis 2 (confidence calibration). |
| Sanam | `2025aa05272` | **Generative / RAG QA (Pipeline B):** Configured local LLM inference via Ollama / LM Studio (`llama3`), built the chunked TF-IDF retrieval + context-grounded RAG prompt pipeline with strict `Unanswerable` abstention rules, and captured answerable & unanswerable execution logs/screenshots. |
| Surendar | `2025aa05428` | **LLM-as-a-Judge Eval (Part B Eval) & Submission Packaging:** Designed and implemented deterministic LLM-as-a-Judge evaluators for **Faithfulness (Groundedness)** and **Answer Relevance**, analyzed answerable vs. unanswerable RAG performance, and compiled all notebooks, logs, screenshots, and contribution records into `<GroupNumber>.zip`. |

---

## Lab Execution & Submission Guide

### 1. Environment Setup (BITS CSIS Virtual Labs / BITS Prayogshala)
1. Install required Python packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Start local LLM server for **Pipeline B** and **LLM-as-a-Judge**:
   * **Ollama:** `ollama serve` and `ollama pull llama3`
   * **LM Studio:** Start local server on port `1234` and set `export LLM_BACKEND=lm_studio`
3. **Fallback Note:** If you encounter any hardware/network limitation on BITS Prayogshala, take a screenshot of the error and save it as `screenshots/bits_prayogshala_issue.png`, then run on your local machine or Google Colab.

### 2. Run End-to-End Pipeline
* **Part A (Extractive QA & Rank-Aware Metrics):** Open and execute all cells in `Part_A_Extractive_QA.ipynb` (or run `python coqa_loader.py && python pipeline_a_extractive.py && python part_a_metrics.py`).
* **Part B (RAG QA & LLM-as-a-Judge):** Open and execute all cells in `Part_B_Generative_RAG_Eval.ipynb` (or run `python pipeline_b_rag.py && python part_b_judge_eval.py`).

### 3. Final `<GroupNumber>.zip` Packaging (Single-Member Submission)
1. Fill in `<BHUVESH_ID>`, `<BIKASH_ID>`, and `<SANAM_ID>` in `README.md`, `Part_A_Extractive_QA.ipynb`, and `Part_B_Generative_RAG_Eval.ipynb`.
2. Save screenshots in `screenshots/`:
   * BITS CSIS Virtual Labs usage screenshot
   * Test case screenshots showing inputs, outputs, and `"Unanswerable"` handling
   * Any BITS Prayogshala issue screenshot (if an alternate platform was used)
3. Package everything into `<GroupNumber>.zip`:
   ```bash
   python package_submission.py --group <GroupNumber>
   ```
