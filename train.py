import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def load_data():
    texts = []
    labels = []

    data_dir = "data"
    for file in os.listdir(data_dir):
        with open(os.path.join(data_dir, file), "r", encoding="utf-8") as f:
            data = json.load(f)
            for item in data:
                combined_text =(f"{item.get('section', '')}"
                                f"{item.get('title', '')}"
                                f"{item.get('description','')}")
                texts.append(combined_text)

                if "ipc" in file:
                    labels.append("IPC")
                elif "bns" in file:
                    labels.append("BNS")
                elif "companies" in file:
                    labels.append("COMPANIES_ACT")
                elif "trademark" in file:
                    labels.append("TRADEMARk")

    return texts, labels

x, y = load_data()

model = Pipeline([("tfidf", TfidfVectorizer(stop_words='english',
                                           max_features=5000)),
                  ("clf",
                   LogisticRegression(max_iter=1000))
                  ])

print("Number of samles:", len(x))
print("Sample text:", x[:3])
print("Labels:", set(y))

model.fit(x,y)

joblib.dump(model, "model.pkl")

print("ML Model trained & saved as model.pkt")