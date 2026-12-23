import pandas as pd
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
