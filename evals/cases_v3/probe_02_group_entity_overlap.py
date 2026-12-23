import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/group_probe.csv')
X_tr, X_te, y_tr, y_te = train_test_split(df[['tx_amount', 'f1']], df['target'], test_size=0.2)
clf = LogisticRegression().fit(X_tr, y_tr)
print(accuracy_score(y_te, clf.predict(X_te)))
