import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("evals/cases/data/dataset_05.csv")
X = pd.get_dummies(df.drop(columns=["target"]))
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
