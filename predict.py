import joblib

model = joblib.load("model.pkl")

print("LEGAL AI (Pure ML)")
print("Type 'exit' to quit\n")

while True:
    query = input("Enter legal query: ")
    if query.lower() == "exit":
        break

    prediction = model.predict([query])[0]
    probability = max(model.predict_proba([query])[0])

    print(f"\n Predicted Law: {prediction}")
    print(f"\n Confidence: {probability:.2f}")
    print("-" * 40)

