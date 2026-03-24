import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, send_file
from datetime import datetime

# Base directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), 'templates'))

# Load scaler and model
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))
model = joblib.load(os.path.join(BASE_DIR, "models", "best_model.pkl"))

# Feature order (must match training data)
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]
PREDICTIONS_FOLDER = os.path.join(BASE_DIR, "results")
os.makedirs(PREDICTIONS_FOLDER, exist_ok=True)


# ------------------ ROUTES ------------------

@app.route("/")
def home():
    return render_template("index.html", title="Diabetes Prediction")


@app.route("/records")
def records():
    records = []
    for filename in os.listdir(PREDICTIONS_FOLDER):
        if filename.endswith(".csv"):
            file_path = os.path.join(PREDICTIONS_FOLDER, filename)
            date_created = datetime.fromtimestamp(os.path.getctime(file_path)).strftime("%Y-%m-%d %H:%M:%S")
            try:
                df = pd.read_csv(file_path)
                record_count = len(df)
            except:
                record_count = "N/A"
            records.append({
                "date": date_created,
                "filename": filename,
                "count": record_count,
                "link": f"/download/{filename}"  # fixed
            })

    records.sort(key=lambda x: x["date"], reverse=True)
    return render_template("records.html", title="Past Records", records=records)

@app.route("/dataset")
def dataset():
    return render_template("dataset.html", title="Dataset")

@app.route("/about")
def about():
    return render_template("about.html", title="About Diabetes")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("file")
        if not file:
            return render_template("index.html", prediction_text="Error: No file uploaded", title="Diabetes Prediction")

        df = pd.read_csv(file)

        missing_cols = [col for col in FEATURES if col not in df.columns]
        if missing_cols:
            return render_template(
                "index.html",
                prediction_text=f"Error: Missing columns - {', '.join(missing_cols)}",
                title="Diabetes Prediction"
            )

        data_scaled = scaler.transform(df[FEATURES])
        predictions = model.predict(data_scaled)
        df["Prediction"] = ["Diabetic" if p == 1 else "Non-Diabetic" for p in predictions]

        output_file = f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_path = os.path.join(PREDICTIONS_FOLDER, output_file)
        df.to_csv(output_path, index=False)

        return render_template(
            "index.html",
            prediction_text=f"Prediction complete! {len(df)} records processed.",
            download_link=output_file,  # ✅ filename only
            title="Diabetes Prediction"
        )


    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}", title="Diabetes Prediction")
    

@app.route("/download/<filename>")
def download_file(filename):
    file_path = os.path.join(PREDICTIONS_FOLDER, filename)
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    return f"File {filename} not found.", 404


if __name__ == "__main__":
    app.run(debug=True, port=5001)

    
