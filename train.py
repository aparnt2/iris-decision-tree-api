import pandas as pd 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier 
from sklearn.metrics import confusion_matrix,accuracy_score
import joblib

iris=load_iris()

df=pd.DataFrame(data=iris.data,columns=iris.feature_names)
df['species']=iris.target
X=df.drop('species',axis=1)
y=df['species']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=DecisionTreeClassifier(max_depth=3)

model.fit(X_train,y_train)

prediction=model.predict(X_test)
print("\n accurancy",accuracy_score(y_test,prediction))
print("\n confusion matrix",confusion_matrix(y_test,prediction))

joblib.dump(model,'models/decision_tree_model.joblib')


