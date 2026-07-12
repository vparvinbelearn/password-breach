"""Smart Attendance with Face Recognition + Biometric Forensics.

Setup: put one face image per student in known_students/, named Student_Name.jpg.
Run: python app.py    Quit: press q in the OpenCV window.
"""

from datetime import datetime; from pathlib import Path; import cv2, face_recognition, pandas as pd

KNOWN_DIR, TOLERANCE, GREEN, RED = Path("known_students"), 0.55, (144, 238, 144), (0, 0, 255)

def require(ok, message):
    if not ok: raise RuntimeError(message)

def load_students():
    if not KNOWN_DIR.is_dir(): raise FileNotFoundError("Missing known_students/ directory.")
    names, vectors = [], []
    for path in sorted(KNOWN_DIR.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}: continue
        faces = face_recognition.face_encodings(face_recognition.load_image_file(path))
        if not faces: print(f"[WARN] No face found in {path.name}; skipped."); continue
        names.append(path.stem.replace("_", " ")); vectors.append(faces[0])
    if not vectors: raise ValueError("known_students/ contains no usable face images.")
    return names, vectors

def log_once(path, logged, name, today):
    if name in logged: return
    now = datetime.now().strftime("%H:%M:%S")
    pd.DataFrame([{"Name": name, "Date": today, "Timestamp": now, "Status": "Authenticated"}]).to_csv(path, mode="a", header=not path.exists(), index=False)
    logged.add(name); print(f"[ALERT] {name} authenticated at {now}")

def main():
    names, known = load_students(); today = datetime.now().strftime("%Y-%m-%d"); ledger = Path(f"attendance_{today}.csv")
    logged = set(pd.read_csv(ledger)["Name"]) if ledger.exists() else set()
    cam = cv2.VideoCapture(0); require(cam.isOpened(), "Default webcam unavailable; check camera index/permissions.")
    print(f"[READY] Loaded {len(names)} students. Ledger: {ledger}. Press q to quit.")
    while True:
        ok, frame = cam.read(); require(ok, "Camera stream returned an empty frame.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); boxes = face_recognition.face_locations(rgb)
        for (top, right, bottom, left), vector in zip(boxes, face_recognition.face_encodings(rgb, boxes)):
            distances = face_recognition.face_distance(known, vector)  # compares 128-D biometric vectors
            best = distances.argmin(); auth = distances[best] <= TOLERANCE
            label, color = (names[best], GREEN) if auth else ("UNAUTHORIZED ACCESS", RED)
            if auth: print(f"[FORENSICS] {label} face distance: {distances[best]:.4f}"); log_once(ledger, logged, label, today)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2); cv2.putText(frame, label, (left, max(25, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv2.imshow("CSE Smart Attendance - Biometric Forensics", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    cam.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    try: main()
    except Exception as exc: print(f"[ERROR] {exc}")
