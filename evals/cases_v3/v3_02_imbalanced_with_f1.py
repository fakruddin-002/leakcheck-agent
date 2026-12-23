import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/imbal.csv')
X_tr, X_te, y_tr, y_te = train_test_split(df[['f1', 'f2']], df['is_fraud'], test_size=0.2, random_state=42)
clf = LogisticRegression().fit(X_tr, y_tr)
preds = clf.predict(X_te)
print(accuracy_score(y_te, preds), f1_score(y_te, preds))
