
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load trained model
model_path = BASE_DIR / "models" / "best_model.joblib"
model = joblib.load(model_path)

# Sample flower data
sample = pd.DataFrame([{
    "SepalLengthCm": 5.1,
    "SepalWidthCm": 3.5,
    "PetalLengthCm": 1.4,
    "PetalWidthCm": 0.2
}])

# Predict species
prediction = model.predict(sample)

print("Predicted species:", prediction[0])
