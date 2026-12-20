import os
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import math
import time
import threading
from datetime import datetime
from ultralytics import YOLO
import streamlit.components.v1 as components
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI/ML Power Plant Safety Camera",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI/ML Edge Vision Safety Camera System")
st.caption("Real-Time Short & Long-Range Monitoring: Helmet | Mobile Phone | Fire | Ergonomics & Man-Down")

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    det_model = YOLO("yolov8n.pt")        # Person (0) & Cell Phone (67)
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton for Ergonomics, Man-Down & Face Blur
    helmet_model = YOLO("helmet.pt") if os.path.exists("helmet.pt") else None
    fire_model = YOLO("fire.pt") if os.path.exists("fire.pt") else None
    return det_model, pose_model, helmet_model, fire_model

det_model, pose_model, helmet_model, fire_model = load_models()

# --- BROWSER SOUND (LONG CONTINUOUS FIRE + SMALL BEEP) & RED SCREEN ---
def update_alarm_effects(sound_placeholder, fire_active, other_alert_active, sound_on):
    js_code = f"""
    <script>
    (function() {{
        const w = window.parent || window;
        const doc = w.document;
        const fireOn = {"true" if fire_active else "false"};
        const otherOn = {"true" if other_alert_active else "false"};
        const soundEnabled = {"true" if sound_on else "false"};

        // 1. BLINKING RED SCREEN FOR FIRE ALARM
        let overlay = doc.getElementById('fire-red-overlay');
        if (fireOn) {{
            if (!overlay) {{
                overlay = doc.createElement('div');
                overlay.id = 'fire-red-overlay';
                overlay.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;pointer-events:none;z-index:999999;box-sizing:border-box;border:16px solid red;background:rgba(255,0,0,0.28);';
                doc.body.appendChild(overlay);
                w._fireBlink = w.setInterval(() => {{
                    if (overlay) overlay.style.opacity = (overlay.style.opacity === '0') ? '1' : '0';
                }}, 250);
            }}
        }} else {{
            if (w._fireBlink) {{
                w.clearInterval(w._fireBlink);
                w._fireBlink = null;
            }}
            if (overlay) overlay.remove();
        }}

        // 2. SOUND ALARMS
        if (!soundEnabled) {{
            if (w._fireOsc) {{
                try {{ w._fireOsc.stop(); w._fireOsc.disconnect(); }} catch (e) {{}}
                w._fireOsc = null;
            }}
            return;
        }}

        if (!w._safetyAudioCtx) {{
            const AudioCtx = w.AudioContext || w.webkitAudioContext;
            if (AudioCtx) w._safetyAudioCtx = new AudioCtx();
        }}
        const ctx = w._safetyAudioCtx;
        if (!ctx) return;
        if (ctx.state === 'suspended') ctx.resume();

        // Long continuous buzz for Fire (off only when normal)
        if (fireOn) {{
            if (!w._fireOsc) {{
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.type = 'sawtooth';
                osc.frequency.setValueAtTime(750, ctx.currentTime);
                gain.gain.setValueAtTime(0.28, ctx.currentTime);
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start();
                w._fireOsc = osc;
            }}
        }} else {{
            if (w._fireOsc) {{
                try {{ w._fireOsc.stop(); w._fireOsc.disconnect(); }} catch (e) {{}}
                w._fireOsc = null;
            }}
            // Small beep for other alarms
            if (otherOn) {{
                const now = Date.now();
                if (!w._lastBeep || (now - w._lastBeep > 1800)) {{
                    w._lastBeep = now;
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'sine';
                    osc.frequency.setValueAtTime(920, ctx.currentTime);
                    gain.gain.setValueAtTime(0.18, ctx.currentTime);
                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.20);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start();
                    osc.stop(ctx.currentTime + 0.20);
                }}
            }}
        }}
    }})();
    </script>
    <!-- {time.time()} -->
    """
    with sound_placeholder:
        components.html(js_code, height=0, width=0)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Input Source")
input_mode = st.sidebar.radio(
    "Select Feed:",
    [
        "Live Browser Video (Laptop / Webcam)",
        "Upload Video Clip",
        "Live Camera / CCTV (Local or RTSP)",
        "Browser Camera Snapshot"
    ]
)

st.sidebar.header("2. Active Safety Modules")
mod_ppe = st.sidebar.checkbox("1. Helmet / No-Helmet Detection", value=True)
mod_fire = st.sidebar.checkbox("2. Fire & Flame Detection", value=True)
mod_bbs = st.sidebar.checkbox("3. Mobile Phone & Man-Down", value=True)
mod_ergo = st.sidebar.checkbox("4. Ergonomics (Spine Bend)", value=True)

st.sidebar.header("3. Range, Privacy & Alarms")
long_range_mode = st.sidebar.checkbox("🔍 Long-Range Zoom (2-Stage Crop)", value=True)
blur_faces = st.sidebar.checkbox("Privacy Face-Blurring", value=True)
enable_sound = st.sidebar.checkbox("🔊 Enable Sound Alarm", value=True)

if helmet_model is None:
    st.sidebar.warning("⚠️ `helmet.pt` not found in repo. Using basic fallback until uploaded.")
if fire_model is None:
    st.sidebar.info("ℹ️ `fire.pt` not found. Using built-in flame detector fallback.")

st.sidebar.header("4. Optional Custom Model")
custom_model_file = st.sidebar.file_uploader("Upload Custom PPE/Fire (.pt)", type=["pt"])
custom_model = None
if custom_model_file is not None:
    tfile_m = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    tfile_m.write(custom_model_file.read())
    custom_model = YOLO(tfile_m.name)
    st.sidebar.success("Custom model loaded!")

# --- FALLBACK FIRE DETECTOR (SHORT & LONG RANGE) ---
def detect_fire_hsv(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_fire = np.array([5, 140, 205], dtype=np.uint8)
    upper_fire = np.array([28, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_fire, upper_fire)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 180:  # Catches small/distant flames too
            x, y, bw, bh = cv2.boundingRect(cnt)
            boxes.append((x, y, x + bw, y + bh))
    return boxes

# --- FRAME PROCESSING ENGINE ---
def process_frame(frame, cfg):
    alerts = []
    fire_detected = False
    h, w, _ = frame.shape

    # ==========================================================
    # 1. FIRE DETECTION (Short & Long Range)
    # ==========================================================
    if cfg["mod_fire"]:
        if fire_model is not None:
            f_imgsz = 960 if cfg["long_range_mode"] else 640
            f_res = fire_model.predict(frame, imgsz=f_imgsz, conf=0.35, verbose=False)[0]
            for box in f_res.boxes:
                fx1, fy1, fx2, fy2 = map(int, box.xyxy[0])
                cname = fire_model.names[int(box.cls[0])].lower()
                if "fire" in cname or "flame" in cname:
                    fire_detected = True
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 3)
                    cv2.putText(frame, f"FIRE {float(box.conf[0]):.2f}", (fx1, max(25, fy1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        else:
            for (fx1, fy1, fx2, fy2) in detect_fire_hsv(frame):
                fire_detected = True
                cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 0, 255), 3)
                cv2.putText(frame, "FIRE DETECTED!", (fx1, max(25, fy1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        if fire_detected:
            alerts.append("CRITICAL: Open Flame / Fire Detected!")

    # ==========================================================
    # 2. STAGE 1: PERSON & SHORT-RANGE PHONE DETECTION
    # ==========================================================
    imgsz_s1 = 960 if cfg["long_range_mode"] else 640
    det_results = det_model.predict(
        frame, imgsz=imgsz_s1, conf=0.35, classes=[0, 67], verbose=False
    )[0]

    persons = []
    global_phones = []
    for box in det_results.boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == 0:
            persons.append((x1, y1, x2, y2))
        elif cls_id == 67:
            global_phones.append((x1, y1, x2, y2))

    # ==========================================================
    # 3. STAGE 2: PERSON CROP FOR HELMET & LONG-RANGE PHONE
    # ==========================================================
    for (px1, py1, px2, py2) in persons:
        pw, ph = px2 - px1, py2 - py1
        if pw < 15 or ph < 30:
            continue

        # Pad and crop person for close-up inspection
        pad_x, pad_y = int(pw * 0.15), int(ph * 0.15)
        cx1, cy1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
        cx2, cy2 = min(w, px2 + pad_x), min(h, py2 + pad_y)
        person_crop = frame[cy1:cy2, cx1:cx2]

        # Upscale distant (small) person crops so helmets & phones are clear
        scale = 1.0
        if cfg["long_range_mode"] and person_crop.shape[0] < 240:
            scale = 240.0 / max(1, person_crop.shape[0])
            crop_infer = cv2.resize(person_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            crop_infer = person_crop

        # --- A. HELMET CHECK ---
        helmet_status = None
        if cfg["mod_ppe"] and cfg["custom_model"] is
