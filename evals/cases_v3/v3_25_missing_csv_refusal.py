import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/does_not_exist.csv')
train_test_split(df, test_size=0.2)
