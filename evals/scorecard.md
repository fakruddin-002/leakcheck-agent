## Benchmark Scorecard: Plain Gemini Baseline vs. LeakCheck Agent
Evaluated on **10 stratified ML test cases** (model: `gemini-3.1-flash-lite`).

| Metric | Plain Gemini (No Tools) | LeakCheck Agent (5 Tools) |
| :--- | :---: | :---: |
| **Exact Verdict Accuracy** | 9/10 (90.0%) | 7/10 (70.0%) |
| **Issue Precision** | 1.000 (TP=7, FP=0) | 0.818 (TP=9, FP=2) |
| **Issue Recall** | 0.700 (TP=7, FN=3) | 0.900 (TP=9, FN=1) |
| **Issue F1 Score** | **0.824** | **0.857** |
| **Clean False-Alarm Rate** | 0/2 (0.0%) | 0/2 (0.0%) |
| **Verified Runnable Fixes** | 0/7 (0.0%) | 5/7 (71.4%) |
| **Avg Latency per Audit** | 10.1s | 28.9s |

### Per-Case Breakdown
| Case | Expected | Baseline Verdict | Agent Verdict | Fix Verified |
| :--- | :--- | :--- | :--- | :---: |
| `01_leaky_standard_scaler` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `07_leaky_smote` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | No |
| `11_fit_scaler_on_test` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `15_csv_duplicates_only` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `16_csv_imbalanced_accuracy` | Confirmed Leakage | Suspected | Clean | No |
| `17_csv_target_leak_num` | Suspected | Suspected | Confirmed Leakage | Yes |
| `19_csv_combo_fraud` | Confirmed Leakage | Confirmed Leakage | Confirmed Leakage | Yes |
| `23_clean_comment_trap` | Clean | Clean | Clean | No |
| `25_clean_csv_balanced` | Clean | Clean | Clean | No |
| `29_edge_non_ml_script` | Cannot Verify | Cannot Verify | Clean | No |
