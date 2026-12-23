import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/dup.csv')
df.drop_duplicates(inplace=True)
X_tr, X_te, y_tr, y_te = train_test_split(df[['f1', 'f2', 'f3']], df['target'], test_size=0.2)
