import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
df=pd.read_csv("data/sample_data.csv")
X=df[["feature1","feature2"]]; y=df["target"]
m=DecisionTreeClassifier(max_depth=3,random_state=42)
print("CV accuracy:",cross_val_score(m,X,y,cv=3).mean())
