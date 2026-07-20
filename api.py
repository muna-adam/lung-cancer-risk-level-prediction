from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)


model = joblib.load("models/best_model.pkl")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Pulmonary Disease Prediction API is running!"
    })

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()


    df = pd.DataFrame([data])

   
    prediction = model.predict(df)[0]

    probability = model.predict_proba(df)[0]


    result = "Yes" if prediction == 1 else "No"

   
    return jsonify({

        "prediction": result,

        "probability": {
            "No": round(float(probability[0]), 4),
            "Yes": round(float(probability[1]), 4)
        }

    })


if __name__ == "__main__":
    app.run(debug=True)