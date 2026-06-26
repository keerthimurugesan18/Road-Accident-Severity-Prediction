from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load Model
model = joblib.load("model.pkl")

# Load Encoders
weather_encoder = joblib.load("weather_encoder.pkl")
road_encoder = joblib.load("road_encoder.pkl")
time_encoder = joblib.load("time_encoder.pkl")
severity_encoder = joblib.load("severity_encoder.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    weather = request.form['weather']
    road = request.form['road']
    time = request.form['time']

    # Encode Inputs
    weather = weather_encoder.transform([weather])[0]
    road = road_encoder.transform([road])[0]
    time = time_encoder.transform([time])[0]

    # Prediction
    prediction = model.predict([[weather, road, time]])

    result = severity_encoder.inverse_transform(prediction)[0]

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)