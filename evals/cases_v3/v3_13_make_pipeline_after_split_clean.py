from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(X_tr, y_tr)
