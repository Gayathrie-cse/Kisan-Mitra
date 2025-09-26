import os
import requests
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_file
from werkzeug.utils import secure_filename
from io import BytesIO

app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

FASTAPI_BACKEND_URL = "http://127.0.0.1:8000"  # FastAPI Kisan Mitra backend


@app.route('/')
def root():
    return render_template('splash.html')


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        login_type = request.form.get("login_type")
        if login_type == "email":
            email = request.form.get("email")
            if email and "@" in email:
                session['user'] = email
                return redirect(url_for("home"))
            else:
                flash("Enter a valid email!")
        elif login_type == "mobile":
            mobile = request.form.get("mobile")
            if mobile and mobile.isdigit() and len(mobile) == 10:
                session['user'] = mobile
                return redirect(url_for("home"))
            else:
                flash("Enter a valid 10-digit mobile number!")
    return render_template("login.html")


@app.route("/home")
def home():
    if 'user' not in session:
        return redirect(url_for("login"))
    return render_template("index.html", session=session)


@app.route("/logout")
def logout():
    session.pop('user', None)
    return redirect(url_for("login"))


@app.route("/predict_image", methods=["POST"])
def predict_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    files = {'file': (secure_filename(file.filename), file.stream, file.mimetype)}
    try:
        response = requests.post(f"{FASTAPI_BACKEND_URL}/predict_image", files=files)
        return jsonify(response.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict_combined", methods=["POST"])
def predict_combined():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    files = {'file': (secure_filename(file.filename), file.stream, file.mimetype)}
    try:
        response = requests.post(f"{FASTAPI_BACKEND_URL}/predict_combined", files=files)
        return jsonify(response.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/query_text", methods=["POST"])
def query_text():
    text_query = request.form.get("farmer_query")
    if not text_query:
        return jsonify({"error": "No query provided"}), 400
    try:
        data = {"farmer_query": text_query}
        response = requests.post(f"{FASTAPI_BACKEND_URL}/query_text", data=data)
        return jsonify(response.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/query_voice", methods=["POST"])
def query_voice():
    if 'file' not in request.files:
        return jsonify({"error": "No audio file uploaded"}), 400
    file = request.files['file']
    files = {'file': (secure_filename(file.filename), file.stream, file.mimetype)}
    try:
        response = requests.post(f"{FASTAPI_BACKEND_URL}/query_voice", files=files, stream=True)
        if response.status_code != 200:
            return jsonify({"error": "Backend error", "details": response.text}), response.status_code
        return send_file(BytesIO(response.content), mimetype="audio/mpeg")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
