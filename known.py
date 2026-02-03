import cv2
import face_recognition
import pickle
import os
import numpy as np
from pathlib import Path
from datetime import datetime

TRAIN_DIR = Path("training")
ENCODINGS_PATH = Path("known_faces/encodings.pkl")
UNKNOWN_DIR = TRAIN_DIR / "Unknown"  # Folder for unknown faces
UNKNOWN_COUNTER = 0  # To give unique filenames

# ------------------------ Load or Initialize Encodings ------------------------
def load_encodings():
    if ENCODINGS_PATH.exists():
        with open(ENCODINGS_PATH, "rb") as f:
            data = pickle.load(f)
        print(f"✅ Loaded {len(data['encodings'])} known faces")
        return data["names"], data["encodings"]
    return [], []

# ------------------------ Save Encodings ------------------------
def save_encodings(names, encodings):
    os.makedirs(ENCODINGS_PATH.parent, exist_ok=True)
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump({"names": names, "encodings": encodings}, f)
    print("💾 Encodings saved.")

# ------------------------ Train Encodings from Folder ------------------------
def train_encodings():
    known_names = []
    known_encodings = []

    if not TRAIN_DIR.exists():
        print("❌ Training folder not found!")
        return [], []

    for person_folder in TRAIN_DIR.glob("*"):
        if not person_folder.is_dir():
            continue
        name = person_folder.name
        for img_path in person_folder.glob("*"):
            try:
                image = face_recognition.load_image_file(img_path)
                image = image.astype(np.uint8)
                locations = face_recognition.face_locations(image, model="hog")
                encs = face_recognition.face_encodings(image, locations)
                for enc in encs:
                    known_names.append(name)
                    known_encodings.append(enc)
            except Exception as e:
                print(f"⚠ Error {img_path.name}: {e}")

    save_encodings(known_names, known_encodings)
    return known_names, known_encodings

# ------------------------ Capture Known Person via Webcam ------------------------
def capture_known_person(person_name, num_samples=5):
    os.makedirs(TRAIN_DIR / person_name, exist_ok=True)
    cap = cv2.VideoCapture(0)
    count = 0
    print(f"📸 Capturing {num_samples} images for {person_name}. Press 'c' to capture.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame")
            break

        cv2.imshow(f"Capture {person_name}", frame)
        key = cv2.waitKey(1)
        if key & 0xFF == ord('c'):
            img_path = TRAIN_DIR / person_name / f"{person_name}_{count}.jpg"
            cv2.imwrite(str(img_path), frame)
            print(f"✅ Captured {img_path}")
            count += 1
            if count >= num_samples:
                break
        elif key & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------------ Save Unknown Face ------------------------
def save_unknown_face(frame):
    global UNKNOWN_COUNTER
    os.makedirs(UNKNOWN_DIR, exist_ok=True)
    filename = UNKNOWN_DIR / f"unknown_{datetime.now().strftime('%H%M%S')}_{UNKNOWN_COUNTER}.jpg"
    cv2.imwrite(str(filename), frame)
    UNKNOWN_COUNTER += 1
    print(f"📸 Saved unknown face: {filename}")

# ------------------------ Real-Time Recognition ------------------------
def recognize_faces():
    known_names, known_encodings = load_encodings()
    cap = cv2.VideoCapture(0)
    print("🎥 Real-time recognition started! Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB and ensure 8-bit
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = rgb_frame.astype(np.uint8)  # ✅ important!

        # Detect faces
        locations = face_recognition.face_locations(rgb_frame, model="hog")
        encodings = face_recognition.face_encodings(rgb_frame, locations)

        for (top, right, bottom, left), face_encoding in zip(locations, encodings):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)

            name = "Unknown"
            if len(face_distances) > 0:
                best_idx = np.argmin(face_distances)
                if matches[best_idx] and face_distances[best_idx] < 0.6:
                    name = known_names[best_idx]

            # Draw rectangle and name
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)

            # Auto-save unknown face and retrain
            if name == "Unknown":
                face_crop = frame[top:bottom, left:right]
                save_unknown_face(face_crop)
                known_names, known_encodings = train_encodings()  # retrain

        cv2.imshow("Auto-Learning Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Exiting...")

# ------------------------ Main ------------------------
if __name__ == "__main__":
    print("1. Capture a new known person via webcam")
    print("2. Start Auto-Learning Recognition")
    choice = input("Enter choice (1/2): ")

    if choice == "1":
        person_name = input("Enter person name: ")
        capture_known_person(person_name, num_samples=5)
        print("✅ Capture complete. You can now run option 2 to recognize faces.")
        train_encodings()
    elif choice == "2":
        recognize_faces()
    else:
        print("❌ Invalid choice")
