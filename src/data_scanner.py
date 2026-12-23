import json
import sys
from pathlib import Path

import pandas as pd

# Ordered by priority so target inference is deterministic across runs
COMMON_TARGET_NAMES = (
    "target",
    "label",
    "y",
    "class",
    "is_fraud",
    "fraud",
    "churn",
    "outcome",
)


def scan_csv(csv_path: str, target_col: str | None = None) -> dict:
    """Inspect a CSV dataset for duplicates, class imbalance, and suspicious target leakage."""
    path = Path(csv_path)
    try:
        df = pd.read_csv(path)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError,
        ValueError,
    ) as exc:
        return {"error": f"Failed to parse CSV '{csv_path}': {exc}"}

    rows, cols = df.shape
    findings: list[dict] = []

    if rows == 0 or cols == 0:
        return {"error": f"CSV file is empty: {csv_path}"}

    # 1. Identify target column deterministically (explicit name > priority list > last column)
    target_assumed = False
    if target_col is None:
        lower_map = {col.lower(): col for col in df.columns}
        for candidate in COMMON_TARGET_NAMES:
            if candidate in lower_map:
                target_col = lower_map[candidate]
                target_assumed = True
                break
        if target_col is None:
            target_col = str(df.columns[-1])
            target_assumed = True
    elif target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found in {csv_path}."}

    # 2. Check exact duplicate rows (risk of train/test overlap unless deduplicated before split)
    dup_count = int(df.duplicated().sum())
    dup_pct = round(dup_count / rows * 100, 2)
    if dup_count > 0:
        findings.append(
            {
                "issue_type": "duplicate_rows_in_dataset",
                "confidence": "Confirmed",
                "evidence": (
                    f"Found {dup_count} exact duplicate rows ({dup_pct}% of {rows} rows). "
                    "Unless deduplicated before splitting, random train_test_split can place "
                    "identical observations in both train and test sets."
                ),
            }
        )

    # 3. Check class imbalance (evaluation warning when accuracy_score is the sole metric)
    unique_targets = int(df[target_col].nunique(dropna=True))
    is_imbalanced = False
    minority_pct = None

    if 2 <= unique_targets <= 10:
        ratios = df[target_col].value_counts(normalize=True)
        minority_label = ratios.idxmin()
        minority_pct = round(float(ratios.min()) * 100, 2)
        if minority_pct < 20.0:
            is_imbalanced = True
            findings.append(
                {
                    "issue_type": "imbalanced_target",
                    "category": "evaluation_warning",
                    "confidence": "Confirmed",
                    "evidence": (
                        f"Target '{target_col}' is imbalanced: minority class '{minority_label}' "
                        f"is only {minority_pct}% of rows. This is an evaluation warning (not data leakage): "
                        "if accuracy_score is the sole metric, it can be misleading."
                    ),
                }
            )

    # 4. Check suspicious target-leaking columns (always 'Suspected' — needs human review)
    target_numeric = None
    if pd.api.types.is_numeric_dtype(df[target_col]):
        target_numeric = df[target_col].astype(float)
    elif unique_targets == 2:
        codes, _ = pd.factorize(df[target_col])
        target_numeric = pd.Series(codes, index=df.index, dtype=float).replace(-1.0, float("nan"))

    if target_numeric is not None and target_numeric.nunique(dropna=True) > 1:
        for col in df.select_dtypes(include="number").columns:
            if col == target_col or df[col].nunique(dropna=True) <= 1:
                continue
            corr = df[col].corr(target_numeric)
            if pd.notna(corr) and abs(float(corr)) >= 0.95:
                findings.append(
                    {
                        "issue_type": "suspected_target_leakage_column",
                        "column": str(col),
                        "confidence": "Suspected",
                        "evidence": (
                            f"Column '{col}' has a {round(abs(float(corr)), 4)} linear correlation "
                            f"with target '{target_col}' (>= 0.95 threshold). Potential leakage risk — "
                            "verify whether this column is legitimately available at prediction time."
                        ),
                    }
                )

    # Check low-cardinality text/categorical columns that map 1-to-1 with target
    for col in df.select_dtypes(exclude="number").columns:
        if col == target_col:
            continue
        n_unique = int(df[col].nunique(dropna=True))
        if 2 <= n_unique <= 20:
            max_targets_per_cat = int(df.groupby(col)[target_col].nunique().max())
            if max_targets_per_cat == 1:
                findings.append(
                    {
                        "issue_type": "suspected_target_leakage_column",
                        "column": str(col),
                        "confidence": "Suspected",
                        "evidence": (
                            f"Categorical column '{col}' ({n_unique} categories) maps 100% "
                            f"one-to-one with target '{target_col}'. This can be a legitimate strong "
                            "predictor or a post-outcome leakage field — human review is required."
                        ),
                    }
                )

    return {
        "file": str(path),
        "rows": rows,
        "columns": cols,
        "target_column": target_col,
        "target_column_assumed": target_assumed,
        "duplicate_rows": dup_count,
        "is_imbalanced": is_imbalanced,
        "minority_class_pct": minority_pct,
        "issues_found": len(findings) > 0,
        "findings": findings,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/data_scanner.py <path_to_data.csv> [target_col]")
        sys.exit(1)

    target = sys.argv[2] if len(sys.argv) > 2 else None
    report = scan_csv(sys.argv[1], target)
    print(json.dumps(report, indent=2))