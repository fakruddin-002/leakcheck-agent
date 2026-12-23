from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
def scale_fit(data):
    return StandardScaler().fit_transform(data)
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
X = scale_fit(X)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
