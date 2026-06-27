from fastapi import FastAPI 
from pydantic import BaseModel
from sklearn.datasets import load_iris
import joblib
app=FastAPI()
iris=load_iris()
target=iris.target_names
model=joblib.load('models/iris_model.joblib')

class Iris(BaseModel):
     sepal_length:float
     sepal_width :float
     petal_length:float
     petal_width:float

@app.post('/predict')
def prediction(x:Iris):
    sample=[[x.sepal_length,x.sepal_width,x.petal_length,x.petal_width]]
    prediction=model.predict(sample)
    result=target[prediction[0]]
    return{
        "prediction":result
    }

