import os
import cv2
import time
import smtplib
import threading
from email.message import EmailMessage
from deepface import DeepFace

SENDER_EMAIL = "saootya2@gmail.com"
APP_PASSWORD = "zteo bvxc yvzb rtbb"  # Replace with your 16-char Gmail App Password
RECEIVER_EMAIL = "pvkrishna@ntpc.co.in"

KNOWN_FACES_DIR = "known_faces"
COOLDOWN_SECONDS = 120

_last_sent = {}
_busy = False
_status_text = "Idle — waiting for a violation."

_last_name = ""

def get_last_detected_name():
    return _last_name
def get_alert_status():
    return _status_text


def _send_email(person_name, violation, frame_bgr=None):
    msg = EmailMessage()
    msg["Subject"] = f"⚠️ Safety Violation Alert: {person_name} ({violation})"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg.set_content(
        f"Safety Violation Detected!\n\n"
        f"Identified Person : {person_name}\n"
        f"Violation Type    : {violation}\n"
        f"Time              : {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
    )

    if frame_bgr is not None:
        ok, buf = cv2.imencode(".jpg", frame_bgr)
        if ok:
            msg.add_attachment(
                buf.tobytes(),
                maintype="image",
                subtype="jpeg",
                filename=f"{person_name}_{violation.replace(' ', '_')}.jpg",
            )

    clean_pw = APP_PASSWORD.replace(" ", "")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(SENDER_EMAIL, clean_pw)
        smtp.send_message(msg)


def send_test_email():
    """Tests Gmail login & delivery immediately."""
    global _status_text
    try:
        _send_email("Test User", "Test Alert (No Image)", None)
        _status_text = f"✅ Test email sent to {RECEIVER_EMAIL}!"
        return True, _status_text
    except Exception as e:
        _status_text = f"❌ Email Error: {e}"
        return False, _status_text


def _identify_and_email(person_crop, full_frame, violation):
    global _busy, _status_text
    try:
        _status_text = f"🔍 Violation ({violation}) — Scanning face..."
        name = "Unknown Person"

        if os.path.exists(KNOWN_FACES_DIR) and len(os.listdir(KNOWN_FACES_DIR)) > 0:
            dfs = DeepFace.find(
                img_path=person_crop,
                db_path=KNOWN_FACES_DIR,
                model_name="SFace",
                enforce_detection=False,
                silent=True,
            )
            if len(dfs) > 0 and not dfs[0].empty:
                matched_path = dfs[0].iloc[0]["identity"]
                name = os.path.splitext(os.path.basename(matched_path))[0].title()
                global _last_name
        _last_name = name
        now = time.time()
        if now - _last_sent.get(name, 0) < COOLDOWN_SECONDS:
            _status_text = f"👤 Face: {name} | ⏳ Cooldown active (email already sent recently)"
            return

        _status_text = f"👤 Face: {name} | 📤 Sending email to {RECEIVER_EMAIL}..."
        _send_email(name, violation, full_frame)
        _last_sent[name] = now
        _status_text = f"✅ Face: {name} | Email SENT ({violation}) at {time.strftime('%H:%M:%S')}"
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
