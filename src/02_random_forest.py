import pandas as pd
from sklearn.ensemble import RandomForestClassifier
df=pd.read_csv("data/sample_data.csv")
X=df[["feature1","feature2"]]; y=df["target"]
m=RandomForestClassifier(n_estimators=100,random_state=42).fit(X,y)
print("Feature importance:",m.feature_importances_)
