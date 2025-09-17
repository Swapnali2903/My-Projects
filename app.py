from flask import Flask, render_template, request, jsonify
import os
import sqlite3
import face_recognition
import cv2
import numpy as np
import pickle

app = Flask(__name__)

# Connect to database
DB_PATH = "faces.db"

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# Route for Home Page
@app.route("/")
def index():
    return render_template("index.html")

# Route to add a new face
@app.route("/add_face", methods=["POST"])
def add_face():
    name = request.form["name"]
    image_path = request.form["image_path"]

    if not os.path.exists(image_path):
        return jsonify({"status": "error", "message": "Image not found."})

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) == 0:
        return jsonify({"status": "error", "message": "No face detected in the image."})

    encoding_blob = pickle.dumps(encodings[0])

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO known_faces (name, encoding) VALUES (?, ?)", (name, encoding_blob))
    conn.commit()
    conn.close()

    return jsonify({"status": "success", "message": f"{name} added to database."})

# Route to get all known faces
@app.route("/show_faces", methods=["GET"])
def show_faces():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM known_faces")
    faces = [row["name"] for row in cursor.fetchall()]
    conn.close()
    return jsonify({"faces": faces})

# Route to recognize a face using webcam
@app.route("/recognize_face", methods=["GET"])
def recognize_face():
    known_names = []
    known_encodings = []

    # Get known faces from database
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name, encoding FROM known_faces")
    known_faces = cursor.fetchall()
    conn.close()

    for name, encoding_blob in known_faces:
        encoding = pickle.loads(encoding_blob)
        known_names.append(name)
        known_encodings.append(encoding)

    if not known_names:
        return jsonify({"status": "error", "message": "No known faces in the database."})

    # Capture image from webcam
    cap = cv2.VideoCapture(0)
    print("Capturing image... Press 's' to capture.")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Capture Face - Press 's' to save", frame)

        key = cv2.waitKey(1)
        if key == ord('s'):
            cv2.imwrite("captured_face.jpg", frame)
            break

    cap.release()
    cv2.destroyAllWindows()

    unknown_image = face_recognition.load_image_file("captured_face.jpg")
    unknown_encodings = face_recognition.face_encodings(unknown_image)

    if len(unknown_encodings) == 0:
        return jsonify({"status": "error", "message": "No face detected."})

    results = face_recognition.compare_faces(known_encodings, unknown_encodings[0])

    if True in results:
        matched_index = results.index(True)
        return jsonify({"status": "success", "message": f"Match found: {known_names[matched_index]}"})
    else:
        return jsonify({"status": "error", "message": "No match found."})

# Route to exit the system
@app.route("/exit", methods=["GET"])
def exit_app():
    return jsonify({"status": "success", "message": "Exiting the system."})

if __name__ == "__main__":
    app.run(debug=True)
