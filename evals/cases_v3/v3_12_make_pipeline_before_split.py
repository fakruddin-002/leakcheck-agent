from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
X = make_pipeline(StandardScaler()).fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
