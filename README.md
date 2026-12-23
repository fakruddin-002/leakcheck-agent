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
- **Production-Pipeline Suite (`evals/eval_v3.py`, v3):** **26/26 (100.0%)** exact verdicts across hardened AST patterns, `Evaluation Warning` rules, pre-split deduplication, CV-only pipelines, and relative CSV paths, plus **3 explicit out-of-scope probes** (temporal, group/entity, and cross-file leakage) printed separately as known blind spots.
- **Worked Example (`examples/leaky_fraud_model.py`):** Exposed a fraud model reporting inflated **`1.0000` Test Accuracy**; after removing pre-split scaling, 25 duplicate rows, and the suspected `post_audit_refund` column, verified performance dropped to **`0.9368` Accuracy**, **`0.0000` F1 Score**, and **`0.3614` ROC AUC**.

> **Benchmark Caveat:** The v2 and v3 suites are synthetic benchmarks designed around the leakage patterns LeakCheck targets; they do not measure performance on arbitrary production codebases or unseen leakage classes.

### Key Engineering Lessons (v1 → Hardened v3)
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
   ├── 4. run_original_script  (src/script_runner.py) -> Isolated subprocess 'before' metrics
   └── 5. verify_fixed_code    (src/script_runner.py) -> Temp-dir run + runtime split check + AST re-scan
   │
   ▼
Authoritative Deterministic Findings & Verdict + Structured JSON Report (CLI & Streamlit UI)
```

---

## Execution Safety & Threat Model

`src/script_runner.py` applies defense-in-depth checks before running scripts locally:
- **AST Allowlist & Call Gate:** Allows only common ML/math libraries (`sklearn`, `pandas`, `numpy`, `imblearn`, `scipy`, etc.) and blocks direct/indirect builtin references (`eval`, `exec`, `open`, `getattr`, `globals`, `__builtins__`), dunder/private attribute escapes (`__class__`, `__subclasses__`, `random._os`), file-writing/pickle I/O methods, and URL/non-`.csv` paths in `read_csv()`.
- **Isolated Temp `cwd`, Staging & Runtime Guards:** Executes scripts inside a disposable temp directory with only validated `.csv` files staged in, blocks outbound network sockets/`urlopen` and non-staged `read_csv()` calls at runtime, strips `GEMINI_API_KEY`, caps BLAS threads/POSIX CPU time, and kills the entire process group on timeout.
- **Prompt-Injection Framing:** Source code returned to Gemini is delimited as untrusted data, and final verdicts/findings are constructed deterministically from scanner outputs.

> **Important Security Boundary:** This runner is a **restricted local subprocess**, **not** an OS-level or container security sandbox. Python AST allowlists and blocklists can be bypassed by deliberately adversarial code. **Only audit and execute scripts you trust or run LeakCheck inside an isolated container/VM.**

---

## Known Limitations

- **Single-file static AST scope:** Cannot reliably detect semantic temporal leakage (using future timestamps), group/entity leakage (same user or patient across splits), cross-file helper imports, or arbitrary runtime variable aliasing.
- **Heuristic CSV signals:** Linear correlation (`>= 0.95`) and 1-to-1 categorical checks can miss non-linear target proxies and can flag legitimate strong domain predictors—`Suspected` findings always require human verification.
- **Target inference:** When no target column is passed explicitly, `data_scanner.py` uses a deterministic priority list (`target`, `label`, `y`, `class`, `is_fraud`, `fraud`, `churn`, `outcome`) and falls back to the last column.
- **Local-only execution:** Not safe for multi-tenant public hosting without containerised, network-disabled execution isolation.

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
# 52 unit, domain-logic, verification, and runner-hardening tests
pytest -v

# 30-case historical v2 deterministic scanner benchmark
python evals/eval_scanners.py

# 26-case v3 production-pipeline benchmark + 3 out-of-scope probes
python evals/eval_v3.py

# Head-to-head Baseline vs. Agent comparison (uses Gemini API)
python evals/eval_compare.py --fresh
```

---

## Project Structure

```text
leakcheck-agent/
├── app.py                    # Streamlit web UI (Live Auditor + Scorecard tabs)
├── src/
│   ├── agent.py              # Multi-tool Gemini agent with deterministic verdict & finding locks
│   ├── ast_scanner.py        # Scope- and alias-aware Python AST leakage detector
│   ├── data_scanner.py       # Deterministic Pandas CSV duplicate, imbalance & leakage scanner
│   └── script_runner.py      # Hardened isolated local runner with runtime split inspection
├── evals/
│   ├── build_eval_suite.py   # Generates 30 historical v2 benchmark cases + anonymised CSVs
│   ├── eval_scanners.py      # Historical v2 deterministic 30-case evaluator
│   ├── eval_v3.py            # Production-pipeline 26-case v3 suite + 3 out-of-scope probes
│   ├── eval_compare.py       # Plain Gemini vs. LeakCheck Agent benchmark harness
│   └── scorecard.md          # Reproducible v2 comparison scorecard
├── tests/
│   └── test_leakcheck.py     # 52 pytest unit, verification, robustness & runner-hardening tests
└── examples/                 # Sample leaky & clean ML scripts + fraud dataset
```