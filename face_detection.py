import cv2
import face_recognition
import numpy as np
import csv
from datetime import datetime
import os


# -------------------------
# Load a face safely
# -------------------------
def load_face_encoding(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    enc = face_recognition.face_encodings(img)

    if len(enc) == 0:
        raise ValueError(f"No face found in: {path}")

    print(f"[OK] Loaded: {path}")
    return enc[0]


# -------------------------
# Load all known faces
# -------------------------
known_face_encodings = []
known_face_names = []

face_folder = "Known_faces"

people = {
    "Roger Federer": "Roger_Feder.jpg",
    "Kholi": "Kholi.jpg",
    "Tom Cruise": "Tom_Cruise.jpg"
}

for name, filename in people.items():
    full_path = os.path.join(face_folder, filename)
    encoding = load_face_encoding(full_path)

    known_face_encodings.append(encoding)
    known_face_names.append(name)

print("\nAll faces loaded successfully.\n")


# --------------------------------
# Create CSV for today's attendance
# --------------------------------
now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

csv_file = open(current_date + ".csv", "w+", newline="")
csv_writer = csv.writer(csv_file)

students_left = known_face_names.copy()


# -------------------------
# Start webcam
# -------------------------
video_capture = cv2.VideoCapture(0)

print("Starting camera... Press Q to quit.\n")

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Camera error!")
        break

    # Resize for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    # Match faces
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

        best_match_index = np.argmin(face_distances)

        name = "Unknown"

        if matches[best_match_index]:
            name = known_face_names[best_match_index]

        # Mark attendance once
        if name in students_left:
            students_left.remove(name)

            time_now = datetime.now().strftime("%H:%M:%S")
            csv_writer.writerow([name, time_now])
            print(f"[Present] {name} at {time_now}")

    # Show webcam feed
    cv2.imshow("Attendance System", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


video_capture.release()
cv2.destroyAllWindows()
csv_file.close()

print("\nAttendance Completed.")


