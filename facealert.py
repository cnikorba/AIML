import os
import cv2
import time
import smtplib
import threading
from email.message import EmailMessage
from deepface import DeepFace

SENDER_EMAIL = "saootya2@gmail.com"
APP_PASSWORD = "YOUR_16_CHAR_APP_PASSWORD"  # Replace with 16-char Gmail App Password
RECEIVER_EMAIL = "pvkrishna@ntpc.co.in"     # All violation alerts go here

KNOWN_FACES_DIR = "known_faces"  # Contains vamshi.jpg and srinivas.jpg
COOLDOWN_SECONDS = 120           # Wait 2 minutes before emailing again for the same person

_last_sent = {}
_busy = False


def _send_email(person_name, violation, frame_bgr):
    msg = EmailMessage()
    msg["Subject"] = f"⚠️ Safety Violation Alert: {person_name} ({violation})"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg.set_content(
        f"Safety Violation Detected!\n\n"
        f"Identified Person : {person_name}\n"
        f"Violation Type    : {violation}\n"
        f"Time              : {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        f"Please find the captured snapshot attached."
    )

    ok, buf = cv2.imencode(".jpg", frame_bgr)
    if ok:
        msg.add_attachment(
            buf.tobytes(),
            maintype="image",
            subtype="jpeg",
            filename=f"{person_name}_{violation.replace(' ', '_')}.jpg",
        )

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(SENDER_EMAIL, APP_PASSWORD)
        smtp.send_message(msg)


def _identify_and_email(person_crop, full_frame, violation):
    global _busy
    try:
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
                # Turns "vamshi.jpg" -> "Vamshi", "srinivas.jpg" -> "Srinivas"
                name = os.path.splitext(os.path.basename(matched_path))[0].title()

        now = time.time()
        if now - _last_sent.get(name, 0) < COOLDOWN_SECONDS:
            return  # Still in cooldown

        _last_sent[name] = now
        _send_email(name, violation, full_frame)
        print(f"[EMAIL SENT] Person: {name} | Violation: {violation} -> {RECEIVER_EMAIL}")
    except Exception as e:
        print(f"[FACE/EMAIL ERROR] {e}")
    finally:
        _busy = False


def trigger_violation_alert(person_crop_unblurred, full_frame, violation):
    """Runs face recognition + email sending in a background thread so video never lags."""
    global _busy
    if _busy or person_crop_unblurred is None or person_crop_unblurred.size == 0:
        return
    _busy = True
    threading.Thread(
        target=_identify_and_email,
        args=(person_crop_unblurred.copy(), full_frame.copy(), violation),
        daemon=True,
    ).start()
