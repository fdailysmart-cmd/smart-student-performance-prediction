from pathlib import Path

import joblib
import pandas as pd

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
WEBSITE_DIR = BASE_DIR / "website"
MODEL_PATH = BASE_DIR / "model" / "student_model.pkl"

model = joblib.load(MODEL_PATH)

app = Flask(
    __name__,
    template_folder=str(WEBSITE_DIR / "templates"),
    static_folder=str(WEBSITE_DIR / "static")
)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        attendance = float(request.form["Attendance"])
        hours = float(request.form["Study_Hours"])
        previous = float(request.form["Previous_Marks"])

        if not (0 <= attendance <= 100):
            return "Invalid Attendance: enter 0 to 100", 400

        if not (0 <= hours <= 10):
            return "Invalid Study Hours: enter 0 to 10", 400

        if not (0 <= previous <= 100):
            return "Invalid Previous Marks: enter 0 to 100", 400

        input_data = pd.DataFrame([{
            "Attendance": attendance,
            "Study_Hours": hours,
            "Previous_Marks": previous
        }])

        prediction = model.predict(input_data)[0]

        return render_template(
            "result.html",
            prediction=f"{prediction:.2f}",
            attendance=attendance,
            hours=hours,
            previous=previous
        )

    except (ValueError, KeyError):
        return "Invalid or Missing Input", 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )
