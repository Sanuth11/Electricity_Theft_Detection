import pickle
import numpy as np
import pandas as pd

from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model and scaler
model = load_model("theft.h5", compile=False)

with open("StandardScaler.pk", "rb") as f:
    scaler = pickle.load(f)


@app.route("/")
@app.route("/index")
def index():
    return render_template("index.html")


@app.route("/login")
def login():
    return render_template("login.html")


@app.route("/upload")
def upload():
    return render_template("upload.html")


@app.route("/chart")
def chart():
    return render_template("chart.html")


@app.route("/performance")
def performance():
    return render_template("performance.html")


@app.route("/prediction")
def prediction():
    return render_template("prediction.html")


@app.route("/preview", methods=["POST"])
def preview():

    file = request.files["datasetfile"]

    df = pd.read_csv(file, encoding="unicode_escape")

    if "Id" in df.columns:
        df.set_index("Id", inplace=True)

    return render_template("preview.html", df_view=df)


@app.route("/predict", methods=["POST"])
def predict():

    try:

        values = [float(v) for v in request.form.values()]

        X = np.array([values])

        X = scaler.transform(X)

        pred = model.predict(X, verbose=0)

        probability = float(pred[0][0])

        if probability >= 0.5:
            result = "Electricity Theft Detected"
        else:
            result = "No Electricity Theft"

        return render_template(
            "prediction.html",
            prediction_text=result,
            probability=f"{probability*100:.2f}%"
        )

    except Exception as e:

        return render_template(
            "prediction.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)