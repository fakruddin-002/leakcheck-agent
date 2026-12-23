import sklearn.impute as imp
from sklearn.metrics import f1_score as f1
from sklearn.model_selection import train_test_split as tts
from sklearn.preprocessing import StandardScaler as SS
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
X = SS().fit_transform(X)
X = imp.SimpleImputer().fit_transform(X)
X_tr, X_te, y_tr, y_te = tts(X, y, test_size=0.5)
print(f1(y_te, y_te))
