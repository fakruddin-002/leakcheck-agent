from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import TargetEncoder
X, y = [[1, 2], [3, 4], [5, 6], [7, 8]], [0, 1, 0, 1]
X = KNNImputer().fit_transform(X)
X = TargetEncoder().fit_transform(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
