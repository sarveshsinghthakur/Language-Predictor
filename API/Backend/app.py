from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pickle
import numpy as np
import os
import csv
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best_model.pkl")
csv_path = os.path.join(BASE_DIR, "..", "..", "Dataset", "language_predictions.csv")

model = None
vectorizer = None
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

try:
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    if os.path.exists(vectorizer_path):
        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)
except Exception as e:
    print(f"Error loading model/vectorizer: {e}")
    model = None
    vectorizer = None

class UserInput(BaseModel):
   text : str
def save_to_csv(user_input: UserInput, prediction: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['text', 'language'])
        writer.writerow([
            user_input.text,
            prediction
        ])

@app.post("/predict")
def predict(user_input: UserInput):
    if model is None:
        return {"error": "Model not loaded"}
    if vectorizer is None:
        return {"error": "Vectorizer not found. Please retrain and save both model and vectorizer."}
    try:
        input_data = vectorizer.transform([user_input.text]).toarray()
        prediction = model.predict(input_data)[0]
        save_to_csv(user_input, prediction)
        return {"prediction": prediction}
    except Exception as e:
        return {"error": str(e)}


@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = os.path.join(BASE_DIR, "..", "..", "Frontend", "Index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()