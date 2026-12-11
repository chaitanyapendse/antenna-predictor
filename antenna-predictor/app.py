import os
from flask import Flask, jsonify, render_template, request
from antennas import REGISTRY

app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/antennas")
def antennas():
    return jsonify([m.info() for m in REGISTRY.values()])


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    module = REGISTRY.get(data.get("antenna"))
    if module is None:
        return jsonify({"error": "Unknown antenna type"}), 400
    try:
        f = float(data.get("frequency"))
    except (TypeError, ValueError):
        return jsonify({"error": "Enter a valid frequency"}), 400
    if f <= 0:
        return jsonify({"error": "Frequency must be positive"}), 400
    return jsonify(module.predict(f))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
