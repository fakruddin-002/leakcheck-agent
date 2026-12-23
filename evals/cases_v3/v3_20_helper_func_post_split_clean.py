from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
def scale_fit(data):
    sc = StandardScaler()
    return sc, sc.fit_transform(data)
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
sc, X_tr = scale_fit(X_tr)
X_te = sc.transform(X_te)
