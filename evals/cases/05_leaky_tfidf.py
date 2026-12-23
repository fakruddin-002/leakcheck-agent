from sklearn.feature_extraction.text import TfidfVectorizer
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
