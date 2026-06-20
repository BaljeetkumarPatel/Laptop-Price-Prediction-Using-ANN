import os
import pickle

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "laptop_price.csv")
MODEL_PATH = os.path.join(BASE_DIR, "ann_model.pkl")

CATEGORICAL_COLUMNS = [
    "Company",
    "TypeName",
    "ScreenResolution",
    "Cpu",
    "Memory",
    "Gpu",
    "OpSys",
]
NUMERICAL_COLUMNS = ["Inches", "Ram", "Weight"]
DROPPED_COLUMNS = ["laptop_ID", "Product"]
TARGET_COLUMN = "Price_euros"

app = Flask(__name__)


def load_training_artifacts():
    df = pd.read_csv(DATASET_PATH, encoding="latin1")
    df["Ram"] = df["Ram"].str.replace("GB", "", regex=False).astype(int)
    df["Weight"] = df["Weight"].str.replace("kg", "", regex=False).astype(float)

    scaler = StandardScaler()
    scaler.fit(df[NUMERICAL_COLUMNS])

    encoded_df = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    encoded_df = encoded_df.drop(columns=DROPPED_COLUMNS)
    feature_columns = encoded_df.drop(TARGET_COLUMN, axis=1).columns.tolist()

    options = {
        column: sorted(df[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }
    options["Ram"] = sorted(df["Ram"].dropna().astype(int).unique().tolist())
    options["Inches"] = sorted(df["Inches"].dropna().astype(float).unique().tolist())
    options["Weight"] = sorted(df["Weight"].dropna().astype(float).unique().tolist())

    defaults = {
        "Company": "Dell" if "Dell" in options["Company"] else options["Company"][0],
        "TypeName": "Notebook" if "Notebook" in options["TypeName"] else options["TypeName"][0],
        "Inches": 15.6,
        "ScreenResolution": (
            "Full HD 1920x1080"
            if "Full HD 1920x1080" in options["ScreenResolution"]
            else options["ScreenResolution"][0]
        ),
        "Cpu": (
            "Intel Core i5 7200U 2.5GHz"
            if "Intel Core i5 7200U 2.5GHz" in options["Cpu"]
            else options["Cpu"][0]
        ),
        "Ram": 8,
        "Memory": "256GB SSD" if "256GB SSD" in options["Memory"] else options["Memory"][0],
        "Gpu": (
            "Intel HD Graphics 620"
            if "Intel HD Graphics 620" in options["Gpu"]
            else options["Gpu"][0]
        ),
        "OpSys": "Windows 10" if "Windows 10" in options["OpSys"] else options["OpSys"][0],
        "Weight": 1.86,
    }

    return df, scaler, feature_columns, options, defaults


def load_model():
    with open(MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


training_df, scaler, feature_columns, form_options, form_defaults = load_training_artifacts()
model = load_model()


def build_feature_frame(payload):
    values = {}

    for column in CATEGORICAL_COLUMNS:
        value = str(payload.get(column, "")).strip()
        if value not in form_options[column]:
            raise ValueError(f"Choose a valid {column}.")
        values[column] = value

    try:
        inches = float(payload.get("Inches"))
        ram = int(payload.get("Ram"))
        weight = float(payload.get("Weight"))
    except (TypeError, ValueError):
        raise ValueError("Inches, RAM, and Weight must be valid numbers.")

    if inches <= 0 or ram <= 0 or weight <= 0:
        raise ValueError("Inches, RAM, and Weight must be greater than zero.")

    feature_row = pd.DataFrame([[0.0] * len(feature_columns)], columns=feature_columns)

    scaled_values = scaler.transform(
        pd.DataFrame([[inches, ram, weight]], columns=NUMERICAL_COLUMNS)
    )[0]
    for column, scaled_value in zip(NUMERICAL_COLUMNS, scaled_values):
        feature_row.at[0, column] = scaled_value

    for column in CATEGORICAL_COLUMNS:
        encoded_column = f"{column}_{values[column]}"
        if encoded_column in feature_row.columns:
            feature_row.at[0, encoded_column] = 1.0

    return feature_row


@app.route("/")
def home():
    return render_template(
        "index.html",
        options=form_options,
        defaults=form_defaults,
        feature_count=len(feature_columns),
        dataset_rows=len(training_df),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        feature_row = build_feature_frame(payload)
        prediction = float(np.ravel(model.predict(feature_row, verbose=0))[0])
        prediction = max(prediction, 0.0)
        return jsonify(
            {
                "ok": True,
                "price": round(prediction, 2),
                "formatted": f"EUR {prediction:,.2f}",
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
