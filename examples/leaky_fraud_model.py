import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("examples/fraud_sample.csv")
X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

# BUG: Scaling before split + keeping post_audit_refund + duplicate rows + accuracy on imbalanced data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
preds = model.predict(X_test)

print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")