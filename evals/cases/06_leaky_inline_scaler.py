from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

X, y = make_classification(n_samples=200, n_features=6, random_state=42)
X_scaled = RobustScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
model = LogisticRegression().fit(X_train, y_train)
print(f"Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
