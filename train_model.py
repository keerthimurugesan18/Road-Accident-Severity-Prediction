import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load Dataset
data = pd.read_csv("dataset.csv")

# Create Label Encoders
weather_encoder = LabelEncoder()
road_encoder = LabelEncoder()
time_encoder = LabelEncoder()
severity_encoder = LabelEncoder()

# Encode categorical columns
data["Weather"] = weather_encoder.fit_transform(data["Weather"])
data["Road_Type"] = road_encoder.fit_transform(data["Road_Type"])
data["Time"] = time_encoder.fit_transform(data["Time"])
data["Severity"] = severity_encoder.fit_transform(data["Severity"])

# Features and Target
X = data[["Weather", "Road_Type", "Time"]]
y = data["Severity"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# Save model and encoders
joblib.dump(model, "model.pkl")
joblib.dump(weather_encoder, "weather_encoder.pkl")
joblib.dump(road_encoder, "road_encoder.pkl")
joblib.dump(time_encoder, "time_encoder.pkl")
joblib.dump(severity_encoder, "severity_encoder.pkl")

print("\nModel saved successfully!")