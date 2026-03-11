
from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)
model = pickle.load(open("../model/yield_model.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    features = request.json['features']
    pred = model.predict([features])[0]
    return jsonify({"predicted_yield": float(pred)})

if __name__ == "__main__":
    app.run(debug=True)
