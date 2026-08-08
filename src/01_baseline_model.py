import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
df=pd.read_csv("data/sample_data.csv")
X=df[["feature1","feature2"]]; y=df["target"]
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=LogisticRegression().fit(Xtr,ytr)
print("Accuracy:",accuracy_score(yte,m.predict(Xte)))
