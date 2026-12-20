import os
import cv2
import time
import smtplib
import threading
import numpy as np
from datetime import datetime, timezone, timedelta
from email.message import EmailMessage

SENDER_EMAIL = "saootya2@gmail.com"
APP_PASSWORD = "YOUR_16_CHAR_APP_PASSWORD"  # Replace with your 16-char Gmail App Password
RECEIVER_EMAIL = "pvkrishna@ntpc.co.in, kssssrinivas@ntpc.co.in"


KNOWN_FACES_DIR = "known_faces"
COOLDOWN_SECONDS = 120
IST = timezone(timedelta(hours=5, minutes=30))

_last_sent = {}
_busy = False
_status_text = "Idle — waiting for a violation."
_last_name = ""

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_known_db = {}


def _extract_face_vec(img_bgr):
    if img_bgr is None or img_bgr.size == 0:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[y:y + h, x:x + w]
    else:
        h, w = gray.shape
        face_roi = gray[int(h * 0.05):int(h * 0.45), int(w * 0.2):int(w * 0.8)]

    if face_roi.size == 0:
        return None
    face_roi = cv2.resize(face_roi, (64, 64))
    face_roi = cv2.equalizeHist(face_roi)
    vec = face_roi.flatten().astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else None


def _load_known_faces():
    if _known_db or not os.path.exists(KNOWN_FACES_DIR):
        return
    for fname in os.listdir(KNOWN_FACES_DIR):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(KNOWN_FACES_DIR, fname)
            img = cv2.imread(path)
            vec = _extract_face_vec(img)
            if vec is not None:
                name = os.path.splitext(fname)[0].title()
                _known_db[name] = vec


def get_alert_status():
    return _status_text


def get_last_detected_name():
    return _last_name


def _send_email(person_name, violation, frame_bgr=None):
    now_ist = datetime.now(IST).strftime("%Y-%m-%d %I:%M:%S %p IST")
    msg = EmailMessage()
    msg["Subject"] = f"⚠️ Safety Violation Alert: {person_name} ({violation})"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg.set_content(
        f"Safety Violation Detected!\n\n"
        f"Identified Person : {person_name}\n"
        f"Violation Type    : {violation}\n"
        f"Time              : {now_ist}\n"
    )

    if frame_bgr is not None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            msg.add_attachment(
                buf.tobytes(),
                maintype="image",
                subtype="jpeg",
                filename=f"{person_name}_{violation.replace(' ', '_')}.jpg",
            )

    clean_pw = APP_PASSWORD.replace(" ", "")
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.ehlo()
            smtp.login(SENDER_EMAIL, clean_pw)
            smtp.send_message(msg)
    except Exception:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as smtp:
            smtp.login(SENDER_EMAIL, clean_pw)
            smtp.send_message(msg)


def send_test_email():
    global _status_text
    try:
        _send_email("Test User", "Test Alert (No Image)", None)
        _status_text = f"✅ Test email sent to {RECEIVER_EMAIL}!"
        return True, _status_text
    except Exception as e:
        _status_text = f"❌ Email Error: {e}"
        return False, _status_text


def _identify_and_email(person_crop, full_frame, violation):
    global _busy, _status_text, _last_name
    try:
        _load_known_faces()
        _status_text = f"🔍 Violation ({violation}) — Matching face..."

        name = "Unknown Person"
        vec = _extract_face_vec(person_crop)
        if vec is not None and _known_db:
            best_name = None
            best_score = -1.0
            for k_name, k_vec in _known_db.items():
                score = float(np.dot(vec, k_vec))
                if score > best_score:
                    best_score = score
                    best_name = k_name
            if best_score >= 0.72:
                name = best_name

        _last_name = name

        now = time.time()
        if now - _last_sent.get(name, 0) < COOLDOWN_SECONDS:
            _status_text = f"👤 Face: {name} | ⏳ Cooldown active (email already sent recently)"
            return

        _status_text = f"👤 Face: {name} | 📤 Sending email to {RECEIVER_EMAIL}..."
        _send_email(name, violation, full_frame)
        _last_sent[name] = now
        now_str = datetime.now(IST).strftime("%I:%M:%S %p IST")
        _status_text = f"✅ Face: {name} | Email SENT ({violation}) at {now_str}"
        print(_status_text)
    except Exception as e:
        _status_text = f"❌ Face/Email Error: {e}"
        print(_status_text)
    finally:
        _busy = False


def trigger_violation_alert(person_crop_unblurred, full_frame, violation):
    global _busy
    if _busy or person_crop_unblurred is None or person_crop_unblurred.size == 0:
        return
    _busy = True
    threading.Thread(
        target=_identify_and_email,
        args=(person_crop_unblurred.copy(), full_frame.copy(), violation),
        daemon=True,
    ).start()
