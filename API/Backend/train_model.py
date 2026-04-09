import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import pickle
import os

print("Downloading dataset...")
data = pd.read_csv("https://raw.githubusercontent.com/amankharwal/Website-data/master/dataset.csv")
print(f"Dataset loaded: {len(data)} rows")

print("Training model and vectorizer...")
cv = CountVectorizer()
x = np.array(data['Text'])
y = np.array(data['language'])
x_new = cv.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(x_new, y, random_state=42, test_size=0.33)

model = MultinomialNB()
model.fit(x_train, y_train)
print(f"Model score: {model.score(x_test, y_test)}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "best_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"Model saved to {model_path}")

with open(vectorizer_path, 'wb') as f:
    pickle.dump(cv, f)
print(f"Vectorizer saved to {vectorizer_path}")

print("Done!")