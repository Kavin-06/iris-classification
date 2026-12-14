
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Load dataset
df = pd.read_csv(BASE_DIR / "data" / "iris.csv")

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Separate input and output
X = df.drop(columns=["Species", "Id"], errors="ignore")
y = df["Species"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model training completed!")
print("Accuracy:", accuracy)

# Create models folder if missing
models_dir = BASE_DIR / "models"
models_dir.mkdir(parents=True, exist_ok=True)

# Save trained model
joblib.dump(model, models_dir / "best_model.joblib")

print("Model saved successfully!")
