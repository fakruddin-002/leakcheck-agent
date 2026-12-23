## Benchmark Scorecard: Plain Gemini Baseline vs. LeakCheck Agent
Evaluated on **10 stratified ML test cases** (model: `gemini-3.1-flash-lite`).

| Metric | Plain Gemini (No Tools) | LeakCheck Agent (5 Tools) |
| :--- | :---: | :---: |
| **Exact Verdict Accuracy** | 7/10 (70.0%) | 10/10 (100.0%) |
| **Issue Precision** | 1.000 (TP=4, FP=0) | 1.000 (TP=10, FP=0) |
| **Issue Recall** | 0.400 (TP=4, FN=6) | 1.000 (TP=10, FN=0) |
| **Issue F1 Score** | **0.571** | **1.000** |
| **Clean False-Alarm Rate** | 0/2 (0.0%) | 0/2 (0.0%) |
| **Verified Runnable Fixes** | 0/7 (0.0%) | 7/7 (100.0%) |
| **Avg Latency per Audit** | 6.4s | 35.0s |

### Per-Case Breakdown
| Case | Expected | Baseline Verdict | Agent Verdict | Fix Verified |
| :--- | :--- | :--- | :--- | :---: |
| `01_leaky_standard_scaler` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `07_leaky_smote` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `11_fit_scaler_on_test` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `15_csv_duplicates_only` | Confirmed Leakage | Clean | Confirmed Leakage | Yes |
| `16_csv_imbalanced_accuracy` | Confirmed Leakage | Clean | Confirmed Leakage | Yes |
| `17_csv_target_leak_num` | Suspected | Clean | Suspected | Yes |
| `19_csv_combo_fraud` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `23_clean_comment_trap` | Clean | Clean | Clean | No |
| `25_clean_csv_balanced` | Clean | Clean | Clean | No |
| `29_edge_non_ml_script` | Cannot Verify | Cannot Verify | Cannot Verify | No |
