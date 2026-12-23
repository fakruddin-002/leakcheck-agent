import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv('data/combo.csv')
X = StandardScaler().fit_transform(df[['f1', 'f2', 'post_audit_refund']])
X_tr, X_te, y_tr, y_te = train_test_split(X, df['is_fraud'], test_size=0.2)
clf = LogisticRegression().fit(X_tr, y_tr)
print(accuracy_score(y_te, clf.predict(X_te)))
