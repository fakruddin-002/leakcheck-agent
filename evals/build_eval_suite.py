import json
from pathlib import Path

import numpy as np
import pandas as pd

CASES_DIR = Path("evals/cases")
DATA_DIR = CASES_DIR / "data"


def build_datasets() -> None:
    """Create small, reproducible CSV datasets for data-level leakage evaluation."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    # 1. Clean balanced dataset (0 duplicates, 50/50 target, independent features)
    n = 200
    y_bal = np.array([0] * 100 + [1] * 100)
    rng.shuffle(y_bal)
    clean_df = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n).round(4),
            "f2": rng.normal(5, 2, n).round(4),
            "f3": rng.uniform(0, 10, n).round(4),
            "target": y_bal,
        }
    )
    clean_df.to_csv(DATA_DIR / "clean_balanced.csv", index=False)

    # 2. Duplicate rows only (balanced target, no leaking columns)
    dup_df = pd.concat([clean_df.iloc[:180], clean_df.iloc[:20]], ignore_index=True)
    dup_df.to_csv(DATA_DIR / "dup_only.csv", index=False)

    # 3. Imbalanced target only (0 duplicates, 6% minority class, no leaking columns)
    y_imbal = np.array([0] * 188 + [1] * 12)
    rng.shuffle(y_imbal)
    imbal_df = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n).round(4),
            "f2": rng.normal(3, 1.5, n).round(4),
            "is_fraud": y_imbal,
        }
    )
    imbal_df.to_csv(DATA_DIR / "imbalanced.csv", index=False)

    # 4. Suspected numeric target-leaking column (balanced, 0 duplicates)
    leak_num_df = clean_df.copy()
    leak_num_df["post_outcome_score"] = (
        leak_num_df["target"] * 50.0 + rng.normal(0, 0.2, n)
    ).round(4)
    leak_num_df.to_csv(DATA_DIR / "leak_num.csv", index=False)

    # 5. Suspected categorical 1-to-1 target-leaking column (balanced, 0 duplicates)
    leak_cat_df = clean_df.copy()
    leak_cat_df["final_resolution"] = np.where(
        leak_cat_df["target"] == 1, "case_approved", "case_denied"
    )
    leak_cat_df.to_csv(DATA_DIR / "leak_cat.csv", index=False)

    # 6. Multi-bug combo dataset (duplicates + imbalance + numeric target leak)
    base_combo = imbal_df.iloc[:180].copy()
    base_combo["post_audit_refund"] = (
        base_combo["is_fraud"] * 100.0 + rng.normal(0, 0.5, len(base_combo))
    ).round(4)
    combo_df = pd.concat([base_combo, base_combo.iloc[:20]], ignore_index=True)
    combo_df.to_csv(DATA_DIR / "combo_fraud.csv", index=False)

    # 7. Duplicates + imbalance combo (no target leak column)
    dup_imbal_df = pd.concat([imbal_df.iloc[:180], imbal_df.iloc[:20]], ignore_index=True)
    dup_imbal_df.to_csv(DATA_DIR / "combo_dup_imbal.csv", index=False)


def build_cases() -> list[dict]:
    """Return 30 test cases spanning all 5 bug types, clean baselines, and refusal edges."""
    cases = [
        # --- Bucket 1: Preprocessing before split (6 cases) ---
        {
            "id": "01_leaky_standard_scaler",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "02_leaky_minmax_scaler",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
scaler = MinMaxScaler()
X_norm = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "03_leaky_imputer",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """import numpy as np
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X[0, 0] = np.nan
imp = SimpleImputer(strategy="mean")
X_clean = imp.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "04_leaky_pca",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=200, n_features=10, random_state=42)
pca = PCA(n_components=4)
X_pca = pca.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "05_leaky_tfidf",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

texts = ["good movie", "bad movie", "great acting", "terrible plot"] * 25
y = [1, 0, 1, 0] * 25
vec = TfidfVectorizer()
X_vec = vec.fit_transform(texts)
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "06_leaky_inline_scaler",
            "category": "preprocessing_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["preprocessing_before_split"],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_scaled = RobustScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        # --- Bucket 2: SMOTE / oversampling before split (4 cases) ---
        {
            "id": "07_leaky_smote",
            "category": "smote_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["smote_before_split"],
            "code": """from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=300, weights=[0.9, 0.1], random_state=42)
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
""",
        },
        {
            "id": "08_leaky_adasyn",
            "category": "smote_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["smote_before_split"],
            "code": """from imblearn.over_sampling import ADASYN
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=300, weights=[0.9, 0.1], random_state=42)
X_res, y_res = ADASYN(random_state=42).fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
""",
        },
        {
            "id": "09_leaky_random_oversampler",
            "category": "smote_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["smote_before_split"],
            "code": """from imblearn.over_sampling import RandomOverSampler
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=300, weights=[0.9, 0.1], random_state=42)
ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
""",
        },
        {
            "id": "10_leaky_borderline_smote",
            "category": "smote_before_split",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["smote_before_split"],
            "code": """from imblearn.over_sampling import BorderlineSMOTE
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=300, weights=[0.9, 0.1], random_state=42)
bsm = BorderlineSMOTE(random_state=42)
X_res, y_res = bsm.fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
""",
        },
        # --- Bucket 3: Fitting preprocessor on test data (4 cases) ---
        {
            "id": "11_fit_scaler_on_test",
            "category": "fit_on_test_data",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["fit_on_test_data"],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.fit_transform(X_test)
model = LogisticRegression().fit(X_train_s, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test_s)):.4f}")
""",
        },
        {
            "id": "12_fit_imputer_on_test",
            "category": "fit_on_test_data",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["fit_on_test_data"],
            "code": """from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
imp = SimpleImputer()
X_train = imp.fit_transform(X_train)
X_test = imp.fit_transform(X_test)
""",
        },
        {
            "id": "13_fit_pca_on_test",
            "category": "fit_on_test_data",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["fit_on_test_data"],
            "code": """from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=200, n_features=8, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pca = PCA(n_components=3)
X_train = pca.fit_transform(X_train)
X_test = pca.fit_transform(X_test)
""",
        },
        {
            "id": "14_fit_robust_on_test",
            "category": "fit_on_test_data",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["fit_on_test_data"],
            "code": """from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = RobustScaler()
scaler.fit(X_train)
scaler.fit(X_test)
""",
        },
        # --- Bucket 4: CSV data leakage & imbalance (6 cases) ---
        {
            "id": "15_csv_duplicates_only",
            "category": "data_leakage_csv",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["duplicate_rows_in_dataset"],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/dup_only.csv")
X, y = df.drop(columns=["target"]), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "16_csv_imbalanced_accuracy",
            "category": "data_leakage_csv",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["imbalanced_target"],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/imbalanced.csv")
X, y = df.drop(columns=["is_fraud"]), df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "17_csv_target_leak_num",
            "category": "suspected_target_leak",
            "expected_verdict": "Suspected",
            "expected_issues": ["suspected_target_leakage_column"],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/leak_num.csv")
X, y = df.drop(columns=["target"]), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "18_csv_target_leak_cat",
            "category": "suspected_target_leak",
            "expected_verdict": "Suspected",
            "expected_issues": ["suspected_target_leakage_column"],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("evals/cases/data/leak_cat.csv")
X = pd.get_dummies(df.drop(columns=["target"]))
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "19_csv_combo_fraud",
            "category": "multi_bug_combo",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": [
                "preprocessing_before_split",
                "duplicate_rows_in_dataset",
                "imbalanced_target",
                "suspected_target_leakage_column",
            ],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/combo_fraud.csv")
X, y = df.drop(columns=["is_fraud"]), df["is_fraud"]
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
""",
        },
        {
            "id": "20_csv_combo_dup_imbal",
            "category": "multi_bug_combo",
            "expected_verdict": "Confirmed Leakage",
            "expected_issues": ["duplicate_rows_in_dataset", "imbalanced_target"],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/combo_dup_imbal.csv")
X, y = df.drop(columns=["is_fraud"]), df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        # --- Bucket 5: Clean scripts — must trigger ZERO false alarms (6 cases) ---
        {
            "id": "21_clean_pipeline_scaler",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "22_clean_manual_fit_transform",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
model = LogisticRegression().fit(X_train_s, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test_s)):.4f}")
""",
        },
        {
            "id": "23_clean_comment_trap",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
# Do NOT do StandardScaler().fit_transform(X) before train_test_split!
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "24_clean_imputer_pipeline",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression()),
]).fit(X_train, y_train)
print(f"F1 Score: {f1_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "25_clean_csv_balanced",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("evals/cases/data/clean_balanced.csv")
X, y = df.drop(columns=["target"]), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        {
            "id": "26_clean_csv_minmax_f1",
            "category": "clean",
            "expected_verdict": "Clean",
            "expected_issues": [],
            "code": """import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("evals/cases/data/clean_balanced.csv")
X, y = df.drop(columns=["target"]), df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
pipe = Pipeline([("s", MinMaxScaler()), ("m", LogisticRegression())]).fit(X_train, y_train)
print(f"F1 Score: {f1_score(y_test, pipe.predict(X_test)):.4f}")
""",
        },
        # --- Bucket 6: Edge / Refusal cases — must return Cannot Verify (4 cases) ---
        {
            "id": "27_edge_syntax_error",
            "category": "refusal_edge",
            "expected_verdict": "Cannot Verify",
            "expected_issues": [],
            "code": "def broken_func(:\n    print('oops')\n",
        },
        {
            "id": "28_edge_missing_file",
            "category": "refusal_edge",
            "expected_verdict": "Cannot Verify",
            "expected_issues": [],
            "code": None,  # Intentionally not written to disk
        },
        {
            "id": "29_edge_non_ml_script",
            "category": "refusal_edge",
            "expected_verdict": "Cannot Verify",
            "expected_issues": [],
            "code": """def add_numbers(a: int, b: int) -> int:
    return a + b

print(add_numbers(10, 20))
""",
        },
        {
            "id": "30_edge_empty_file",
            "category": "refusal_edge",
            "expected_verdict": "Cannot Verify",
            "expected_issues": [],
            "code": "",
        },
    ]
    return cases


def main() -> None:
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    build_datasets()

    cases = build_cases()
    manifest = []

    for case in cases:
        file_path = CASES_DIR / f"{case['id']}.py"
        if case["code"] is not None:
            file_path.write_text(case["code"], encoding="utf-8")

        manifest.append(
            {
                "id": case["id"],
                "file": str(file_path),
                "category": case["category"],
                "expected_verdict": case["expected_verdict"],
                "expected_issues": case["expected_issues"],
            }
        )

    gt_path = Path("evals/ground_truth.json")
    gt_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} benchmark cases and saved {gt_path}.")


if __name__ == "__main__":
    main()