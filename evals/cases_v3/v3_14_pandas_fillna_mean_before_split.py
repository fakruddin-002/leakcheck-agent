import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.DataFrame({'a': [1.0, None, 3.0, 4.0], 'y': [0, 1, 0, 1]})
X = df[['a']]
X = X.fillna(X.mean())
X_tr, X_te, y_tr, y_te = train_test_split(X, df['y'], test_size=0.5)
