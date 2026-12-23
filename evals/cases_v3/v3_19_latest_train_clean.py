from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X, y = [[1], [2], [3], [4]], [0, 1, 0, 1]
latest_train, holdout_x, y_tr, y_te = train_test_split(X, y, test_size=0.5)
sc = StandardScaler()
latest_train = sc.fit_transform(latest_train)
holdout_x = sc.transform(holdout_x)
