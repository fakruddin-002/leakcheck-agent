# LeakCheck Agent

**An evidence-first AI agent that audits Python ML pipelines for data leakage, inspects referenced CSV datasets, and verifies candidate fixes via deterministic runtime checks.**

Most LLM code reviewers only read code text—they miss hidden dataset bugs and cannot verify whether a suggested fix actually runs or resolves the issue. LeakCheck combines deterministic Python scanners (AST + Pandas) with Gemini tool-calling and a restricted local execution runner to produce reproducible **before-vs-after** metric evidence.

---

## Why an Agent Instead of a Plain LLM Prompt?

Evaluated on an author-created **10-case blind stratified synthetic benchmark** (`gemini-3.1-flash-lite`, v2) with anonymised CSV filenames (`dataset_01.csv`–`dataset_07.csv`) so the plain-LLM baseline cannot guess dataset bugs from filenames:

| Metric | Plain Gemini (No Tools) | LeakCheck Agent (5 Tools) |
| :--- | :---: | :---: |
| **Exact Verdict Accuracy** | 7/10 (70.0%) | **10/10 (100.0%)** |
| **Issue Precision** | 1.000 (TP=4, FP=0) | **1.000 (TP=10, FP=0)** |
| **Issue Recall** | 0.400 (TP=4, FN=6) | **1.000 (TP=10, FN=0)** |
| **Issue F1 Score** | 0.571 | **1.000** |
| **Clean False-Alarm Rate** | 0/2 (0.0%) | **0/2 (0.0%)** |
| **Verified Runnable Fixes** | 0/7 (0.0%) | **7/7 (100.0%)** |
| **Avg Latency per Audit** | 6.4s | 35.0s |

- **Deterministic Scanner Suite (`evals/eval_scanners.py`, v2 synthetic suite):** **30/30 (100.0%)** exact verdicts, **1.000 F1**, **0/6 (0.0%)** false alarms on clean scripts (including comment-decoy traps and refusal edge cases).
- **Worked Example (`examples/leaky_fraud_model.py`):** Exposed a fraud model reporting inflated **`1.0000` Test Accuracy**; after removing pre-split scaling, 25 duplicate rows, and the suspected `post_audit_refund` column, verified performance dropped to **`0.9368` Accuracy**, **`0.0000` F1 Score**, and **`0.3614` ROC AUC**.

> **Benchmark Caveat:** The v2 10-case and 30-case suites are synthetic benchmarks designed around the leakage patterns LeakCheck targets; they do not measure performance on arbitrary production codebases or unseen leakage classes.

### Key Engineering Lessons (v1 → Hardened v2)
1. **Deterministic authority over LLM prose:** In v1, the agent scored 7/10 exact verdicts (`0.857` F1) due to LLM schema drift. Verdicts, findings, before/after metrics, and fix verification are now locked deterministically in Python—Gemini cannot invent or drop scanner findings.
2. **Real fix verification:** `verify_fixed_code` inspects `train_test_split()` at runtime to confirm non-zero split execution, printed metrics, genuine AST changes, zero train/test duplicate row overlap, removal of suspected leakage columns from features, and imbalance-appropriate metrics.
3. **Domain precision:** Class imbalance is classified as an **`Evaluation Warning`** (not data leakage) and only fires when `accuracy_score` is the sole metric. Pre-split deduplication (`df = df.drop_duplicates()` or `inplace=True`) suppresses duplicate-row leakage alarms.

---

## What It Detects

1. **Preprocessing Before Split (`preprocessing_before_split`)** — scikit-learn transformers (`StandardScaler`, `MinMaxScaler`, `SimpleImputer`, `KNNImputer`, `SelectKBest`, `TargetEncoder`, `ColumnTransformer`, `TfidfVectorizer`, `PCA`, etc.), `Pipeline`/`make_pipeline`, import aliases, same-line calls inside `train_test_split(...)`, preprocessing before `cross_val_score`/`cross_validate`, same-file helper functions, and pandas global-stat imputation (e.g., `X.fillna(X.mean())`).
2. **Oversampling Before Split (`smote_before_split`)** — `SMOTE`, `BorderlineSMOTE`, `ADASYN`, `RandomOverSampler`, `RandomUnderSampler`, `SMOTETomek`, and `SMOTEENN` fitted before splitting.
3. **Fitting on Test Data (`fit_on_test_data`)** — `.fit()`, `.fit_transform()`, or `.fit_resample()` called on test-split variables (tracked via `train_test_split` unpacking and token-based names such as `X_test`, `X_te`, `X_val`, `X_holdout`).
4. **Dataset-Level Risks (`duplicate_rows_in_dataset`, `suspected_target_leakage_column`)** — exact duplicate rows when no pre-split deduplication is present, plus high linear correlation (`>= 0.95`) or 1-to-1 low-cardinality categorical mappings flagged strictly as **`Suspected`** for human review.
5. **Misleading Metrics on Imbalanced Targets (`imbalanced_target` → `Evaluation Warning`)** — `<20%` minority class targets evaluated solely with `accuracy_score`.

**Deterministic Verdicts:** `Confirmed Leakage` · `Suspected` · `Evaluation Warning` · `Clean` · `Cannot Verify`

---

## Architecture

```text
User Script (.py)
   │
   ▼
LeakCheck Agent (src/agent.py) ──► Gemini Tool-Calling Loop (validated args + target lock)
   ├── 1. scan_script_ast      (src/ast_scanner.py)   -> Scope- & alias-aware AST leakage scan
   ├── 2. read_script          (src/agent.py)         -> Path-restricted source (untrusted-data framing)
   ├── 3. scan_csv_data        (src/data_scanner.py)  -> Duplicates, imbalance & suspected leakage cols
   ├── 4. run_original_script  (src/script_runner.py) -> Restricted subprocess 'before' metrics
   └── 5. verify_fixed_code    (src/script_runner.py) -> Temp-dir run + runtime split check + AST re-scan
   │
   ▼
Authoritative Deterministic Findings & Verdict + Structured JSON Report (CLI & Streamlit UI)