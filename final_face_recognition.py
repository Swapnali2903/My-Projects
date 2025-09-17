import face_recognition
import cv2
import numpy as np

# Load images
known_image_path = input("Enter the path of the known image: ")
unknown_image_path = input("Enter the path of the unknown image: ")

# Load and encode images
known_image = face_recognition.load_image_file(known_image_path)
unknown_image = face_recognition.load_image_file(unknown_image_path)

# Detect faces and encode
known_encodings = face_recognition.face_encodings(known_image)
unknown_encodings = face_recognition.face_encodings(unknown_image)

if len(known_encodings) == 0 or len(unknown_encodings) == 0:
    print("⚠️ Error: No face detected in one or both images.")
else:
    # Compare faces
    match_results = face_recognition.compare_faces([known_encodings[0]], unknown_encodings[0])

    if match_results[0]:
        print("✅ Match Found! Faces are the same.")
    else:
        print("❌ No Match! Faces are different.")
