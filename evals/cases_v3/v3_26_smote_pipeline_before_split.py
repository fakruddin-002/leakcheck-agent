from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
X, y = [[1], [2], [3], [4]], [0, 0, 0, 1]
pipe = Pipeline([('smote', SMOTE())])
X, y = pipe.fit_resample(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5)
