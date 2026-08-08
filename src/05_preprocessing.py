import pandas as pd
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("data/sample_data.csv")
X=df[["feature1","feature2"]]
print(StandardScaler().fit_transform(X)[:5])
