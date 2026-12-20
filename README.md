# Advanced NLP Assignment: Building and Evaluating Question Answering Systems (Group 96)

## Group Member Contribution Table

| NAME | ID | CONTRIBUTION |
|---|---|---|
| Bhuvesh | `2025aa05972` | **Data Prep & Extractive QA (Pipeline A):** Loaded `stanfordnlp/coqa` from Hugging Face, preprocessed multi-turn history + passages + unanswerable flags, implemented the encoder-based extractive QA (`deepset/roberta-base-squad2`) that outputs Top-K ranked spans with confidence scores and an explicit `no_answer_flag`. |
| Bikash | `2025aa05520` | **Rank-Aware Metrics & Critical Analysis (Part A Eval):** Implemented `Recall@K`, `MRR` and `MAP` from scratch (strict matching, answerable/extractable subsets), no-answer-flag metrics, rank-1 calibration (ECE/Brier), the `Recall@K (K=1..10)` plot, isolated Low-Recall@1 / High-MRR cases and wrote Critical Analyses 1 and 2. |
| Sanam | `2025aa05272` | **Generative / RAG QA (Pipeline B):** Built the unified local-LLM client (Hugging Face / Ollama / LM Studio), the chunked TF-IDF retrieval + context-grounded RAG prompt with strict `Unanswerable` abstention, the seeded evaluation-subset sampler, retrieval-coverage diagnostics, and captured answerable / unanswerable execution logs. |
| Surendar | `2025aa05428` | **LLM-as-a-Judge Eval (Part B Eval), Lab Run & Packaging:** Designed the Faithfulness and Answer-Relevance judges, the judge-vs-gold validation and abstention analysis, ran both notebooks on BITS Prayogshala (screenshots taken from this lab account), and compiled the submission zip. |

## Models actually used
* Pipeline A: `deepset/roberta-base-squad2` (encoder, extractive).
* Pipeline B generator: **the model recorded in the `model_used` column of `data/pipeline_b_outputs.json`** (default `Qwen/Qwen2.5-3B-Instruct` through Hugging Face on BITS Prayogshala; Ollama / LM Studio are supported through `LLM_BACKEND`).
* Judge: the model recorded in the `judge_model` column of `data/part_b_judge_scores.csv`.

## Files
| File | Purpose |
|---|---|
| `coqa_loader.py` | Load CoQA, build turn-level records with history, gold evidence and unanswerable flags |
| `pipeline_a_extractive.py` | Pipeline A: Top-10 spans + confidence + no-answer flag |
| `part_a_metrics.py` | Recall@K, MRR, MAP from scratch; plot; knee, calibration, no-answer metrics, auto-analysis |
| `local_llm_engine.py` | One client for HF / Ollama / LM Studio (no silent fallback; records the model used) |
| `pipeline_b_rag.py` | Pipeline B: chunking, TF-IDF retrieval, grounded prompt, abstention, diagnostics |
| `part_b_judge_eval.py` | Faithfulness and Answer-Relevance judges, QA quality, judge-vs-gold agreement |
| `Part_A_Extractive_QA.ipynb`, `Part_B_Generative_RAG_Eval.ipynb` | Executable notebooks with outputs |
| `package_submission.py` | Pre-submission checks + builds `<Group>.zip` |

## Evaluation protocol (Part A)
* **Relevance (strict):** a span is relevant if token-F1 with the gold answer >= 0.5, or it contains the gold tokens contiguously and is at most `2*len(gold)+2` tokens long. The CoQA rationale sentence is *not* a target.
* **Headline subset:** answerable turns whose gold answer is not yes/no (a span extractor cannot output yes/no). Results for *answerable*, *all turns* (unanswerable credited when the flag fires) and the *lenient* matching of our first draft are printed side by side.
* **MAP:** `AP = (1/R) * sum P@k * rel_k` with `R` = relevant spans in the Top-10 list.
* **No-answer flag:** precision / recall / F1 with a threshold sweep over `P(no answer)`.

## Evaluation protocol (Part B)
* The evaluation subset is a seeded random sample over many stories (default 30 answerable + 15 unanswerable turns).
* **Faithfulness:** LLM judge, label verdicts (`supported` / `partially_supported` / `unsupported`), reason written first. Abstentions make no claim and are scored 1.0 without an LLM call. Abstention *correctness* is reported separately.
* **Answer relevance:** LLM judge that sees only question + answer (`direct` / `partial` / `irrelevant`) plus a deterministic circular-wording cap at 0.5. Computed on answered turns only.
* **Judge validation:** agreement between judge scores and CoQA gold (F1 >= 0.5), and how many hallucinated answers the judge catches.

## Lab execution guide (BITS Prayogshala / CSIS Virtual Labs)
1. `pip install -r requirements.txt` (if the lab blocks installs, take a screenshot and continue on Colab).
2. Optional server backends: `ollama serve && ollama pull llama3` then `export LLM_BACKEND=ollama RAG_MODEL=llama3 JUDGE_MODEL=<another model>`; or LM Studio on port 1234 with `LLM_BACKEND=lm_studio`. Default is `LLM_BACKEND=hf`.
3. Prefer a **different judge model** than the generator: `export JUDGE_HF_MODEL=<hf model id>`.
4. Run Part A: all cells of `Part_A_Extractive_QA.ipynb` (or `python coqa_loader.py && python pipeline_a_extractive.py && python part_a_metrics.py`).
5. Run Part B: all cells of `Part_B_Generative_RAG_Eval.ipynb` (or `python pipeline_b_rag.py && python part_b_judge_eval.py`).
6. Screenshots in `screenshots/`: Virtual Lab usage, test cases with inputs/outputs, `Unanswerable` handling, and (only if a problem occurred) `bits_prayogshala_issue.png`.
7. `python package_submission.py --group Group96`.
