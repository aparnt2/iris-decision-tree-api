# Iris Decision Tree API

This project predicts the Iris flower species using a Decision Tree Classifier.

The model is trained on the Iris dataset and deployed using FastAPI.

## Features

* Decision Tree Classification
* Iris dataset
* FastAPI backend
* Joblib model saving and loading
* Swagger UI for API testing
* Accuracy and confusion matrix evaluation

## Algorithm Used

Decision Tree Classifier

A Decision Tree predicts using if/else style questions.
It splits the data based on feature values and reaches a final prediction at the leaf node.

## Input Features

* sepal_length
* sepal_width
* petal_length
* petal_width

## Target Classes

* setosa
* versicolor
* virginica

## Project Structure

```text
iris-decision-tree-api/
│
├── assets/
│   ├── swagger.png
│   └── prediction.png
│
├── models/
│   └── decision_tree_model.joblib
│
├── train.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## API Endpoint

POST `/predict`

## Example Input

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

## Example Output

```json
{
  "prediction": "setosa"
}
```

## How to Run

Install dependencies:


pip install -r requirements.txt


Train the model:


python train.py


Run the FastAPI app:


uvicorn main:app --reload


Open Swagger UI:


http://127.0.0.1:8000/docs


## Screenshots

### Swagger UI

![Swagger UI](assets/swagger.png)

### Successful Prediction

![Prediction Output](assets/prediction.png)

## Model Performance

The Decision Tree model was evaluated using accuracy score and confusion matrix.

Example result:


Accuracy: 1.0


## What I Learned

* How Decision Tree works
* Root node, decision node, and leaf node
* How `max_depth` controls overfitting
* How to train a Decision Tree model
* How to save and load a model using joblib
* How to create an ML API using FastAPI
* How to document and push an ML project to GitHub


