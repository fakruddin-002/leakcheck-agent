# LeakCheck Agent

**An evidence-first AI agent that audits Python ML pipelines for data leakage, inspects referenced CSV datasets, and verifies fixes inside a sandboxed runner.**

Most LLM code reviewers only read code text—they miss hidden dataset bugs and cannot prove their suggested fix even runs. LeakCheck combines deterministic Python scanners (AST + Pandas) with Gemini tool-calling and a security-gated execution sandbox to deliver reproducible **before-vs-after** metric proof.

---

## Why an Agent Instead of a Plain LLM Prompt?

Evaluated on a **10-case blind stratified benchmark** (`gemini-3.1-flash-lite`) with anonymised CSV filenames (`dataset_01.csv`–`dataset_07.csv`) so the baseline cannot guess dataset issues from file names:

| Metric | Plain Gemini (No Tools) | LeakCheck Agent (5 Tools) |
| :--- | :---: | :---: |
| **Exact Verdict Accuracy** | 7/10 (70.0%) | **10/10 (100.0%)** |
| **Issue Precision** | 1.000 (TP=4, FP=0) | **1.000 (TP=10, FP=0)** |
| **Issue Recall** | 0.400 (TP=4, FN=6) | **1.000 (TP=10, FN=0)** |
| **Issue F1 Score** | 0.571 | **1.000** |
| **Clean False-Alarm Rate** | 0/2 (0.0%) | **0/2 (0.0%)** |
| **Verified Runnable Fixes** | 0/7 (0.0%) | **7/7 (100.0%)** |
| **Avg Latency per Audit** | 6.4s | 35.0s |

* **Full Deterministic Benchmark (`evals/eval_scanners.py`):** **30/30 (100.0%)** exact verdicts, **1.000 F1**, **0/6 (0.0%)** false alarms on clean scripts (including comment-decoy traps and refusal edge cases).
* **Real-World Example (`examples/leaky_fraud_model.py`):** Exposed a fraud model reporting fake **`1.0000` Test Accuracy**; after removing pre-split scaling, 25 duplicate rows, and the suspected `post_audit_refund` leakage column, verified performance dropped to **`0.9368` Accuracy**, **`0.0000` F1 Score**, and **`0.3614` ROC AUC**.

### Key Engineering Lesson (v1 → v2 Iteration)
In our v1 evaluation, the agent scored 7/10 exact verdicts (`0.857` F1) due to LLM schema drift (renaming issue labels and overriding tool findings), while the baseline cheated off descriptive CSV filenames (`dup_only.csv`, `leak_num.csv`). For v2, we:
1. Locked `verdict`, `before_metrics`, `after_metrics`, and `fix_verified` deterministically in Python while constraining LLM findings to a strict Pydantic `Literal` enum.
2. Anonymised all benchmark CSVs and script paths for a true blind evaluation.

---

## What It Detects

1. **Preprocessing Before Split (`preprocessing_before_split`)** — `StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `TfidfVectorizer`, `PCA`, etc. fitted before `train_test_split()`.
2. **Oversampling Before Split (`smote_before_split`)** — `SMOTE`, `ADASYN`, `BorderlineSMOTE`, `RandomOverSampler` applied prior to splitting.
3. **Fitting on Test Data (`fit_on_test_data`)** — `.fit()` or `.fit_transform()` mistakenly called on test variables instead of `.transform()`.
4. **Dataset-Level Leakage (`duplicate_rows_in_dataset`, `suspected_target_leakage_column`)** — exact duplicate rows leaking across splits, plus high-correlation (`>= 0.95`) or 1-to-1 categorical columns flagged strictly as **`Suspected`** for human review.
5. **Misleading Metrics on Imbalanced Targets (`imbalanced_target`)** — detects `<20%` minority class targets paired with plain `accuracy_score`.

---

## Architecture & Security Guardrails

```text
User Script (.py)
   │
   ▼
LeakCheck Agent (src/agent.py) ──► Gemini Tool-Calling Loop
   ├── 1. scan_script_ast      (src/ast_scanner.py)   -> Line-exact AST analysis
   ├── 2. read_script          (src/agent.py)         -> Path-restricted numbered source
   ├── 3. scan_csv_data        (src/data_scanner.py)  -> Duplicates, imbalance, leakage cols
   ├── 4. run_original_script  (src/script_runner.py) -> Sandboxed 'before' metrics
   └── 5. verify_fixed_code    (src/script_runner.py) -> Temp-dir execution + AST re-scan
   │
   ▼
Deterministic Verdict Lock + Structured JSON Report (CLI & Streamlit UI)
```

**Sandbox Safety Gates (`src/script_runner.py`):**
* **AST Import Allowlist:** Permits only safe ML/math libraries (`sklearn`, `pandas`, `numpy`, `imblearn`, `scipy`, etc.); blocks `os`, `subprocess`, `requests`, etc. before execution.
* **Write & Eval Blocking:** Blocks `eval`, `exec`, `open`, `.to_csv()`, `.unlink()`, and OS methods so candidate fixes cannot modify local files.
* **Secret Stripping:** Clears `GEMINI_API_KEY` from the child process environment.
* **Hard Timeouts & Path Locking:** Enforces a 15s execution timeout and blocks parent-directory traversal (`../`) or `.env` access.

---

## Quickstart

```bash
# 1. Clone and create virtual environment
git clone [https://github.com/fakruddin-002/leakcheck-agent.git](https://github.com/fakruddin-002/leakcheck-agent.git)
cd leakcheck-agent
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure Gemini API key (never commit .env)
echo 'GEMINI_API_KEY="your_api_key_here"' > .env
echo 'GEMINI_MODEL="gemini-3.1-flash-lite"' >> .env

# 4. Run the Streamlit Web UI
streamlit run app.py

# Or run from the CLI
python src/agent.py examples/leaky_fraud_model.py
```

### Run Tests & Benchmarks (Zero API Cost)
```bash
# 13 unit & security guardrail tests
pytest -v

# 30-case deterministic scanner benchmark
python evals/eval_scanners.py

# Head-to-head Baseline vs. Agent comparison (uses Gemini API)
python evals/eval_compare.py --fresh
```

---

## Project Structure

```text
leakcheck-agent/
├── app.py                  # Streamlit web UI (Live Auditor + Scorecard tabs)
├── src/
│   ├── agent.py            # Multi-tool Gemini agent with deterministic verdict locking
│   ├── ast_scanner.py      # Python AST code-level leakage detector
│   ├── data_scanner.py     # Pandas CSV duplicate, imbalance & target-leakage scanner
│   └── script_runner.py    # AST-gated sandboxed runner with timeouts & secret stripping
├── evals/
│   ├── build_eval_suite.py # Generates 30 benchmark cases + anonymised CSVs
│   ├── eval_scanners.py    # Deterministic 30-case evaluator
│   ├── eval_compare.py     # Plain Gemini vs. LeakCheck Agent benchmark harness
│   └── scorecard.md        # Reproducible v2 comparison scorecard
├── tests/
│   └── test_leakcheck.py   # 13 pytest unit and security guardrail tests
└── examples/               # Sample leaky & clean ML scripts + fraud dataset
```