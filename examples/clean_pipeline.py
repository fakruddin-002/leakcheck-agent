from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(
    n_samples=500, n_features=10, n_informative=4, random_state=42
)

# CLEAN: Split first so the test set stays completely untouched
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipe = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(random_state=42)),
    ]
)

pipe.fit(X_train, y_train)
preds = pipe.predict(X_test)

print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}")