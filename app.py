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
        if cfg["mod_ppe"] and cfg["custom_model"] is None:
            if helmet_model is not None:
                head_crop = crop_infer[:int(crop_infer.shape[0] * 0.55), :]
                h_res = helmet_model.predict(head_crop, imgsz=320, conf=0.35, verbose=False)[0]
                has_helmet = False
                no_helmet = False
                for hbox in h_res.boxes:
                    cname = helmet_model.names[int(hbox.cls[0])].lower()
                    if "no" in cname or "without" in cname or "head" in cname:
                        no_helmet = True
                    elif "helmet" in cname or "hardhat" in cname:
                        has_helmet = True

                if has_helmet and not no_helmet:
                    helmet_status = "HELMET"
                else:
                    helmet_status = "NO HELMET"
                    alerts.append("PPE Violation: Person Without Helmet")
            else:
                # Fallback color heuristic if helmet.pt is not uploaded yet
                head_h = max(10, int(ph * 0.22))
                head_roi = frame[max(0, py1):min(h, py1 + head_h), max(0, px1):min(w, px2)]
                if head_roi.size > 0:
                    hsv_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
                    bright_mask = cv2.inRange(hsv_head, (0, 70, 140), (180, 255, 255))
                    ratio = np.sum(bright_mask > 0) / (head_roi.shape[0] * head_roi.shape[1])
                    if ratio < 0.12:
                        helmet_status = "NO HELMET"
                        alerts.append("PPE Alert: No Helmet Detected")
                    else:
                        helmet_status = "HELMET"

        # --- B. MOBILE PHONE CHECK (Short & Long Range) ---
        using_phone = False
        if cfg["mod_bbs"]:
            # 1) Check Stage-1 global phones overlapping this person
            for (mx1, my1, mx2, my2) in global_phones:
                if mx1 < px2 and mx2 > px1 and my1 < py2 and my2 > py1:
                    using_phone = True
                    cv2.rectangle(frame, (mx1, my1), (mx2, my2), (0, 165, 255), 2)
                    break

            # 2) Long-range boost: scan upscaled person crop for phone
            if not using_phone and cfg["long_range_mode"]:
                p_res = det_model.predict(
                    crop_infer, imgsz=320, conf=0.25, classes=[67], verbose=False
                )[0]
                for mbox in p_res.boxes:
                    using_phone = True
                    bx1, by1, bx2, by2 = mbox.xyxy[0].cpu().numpy() / scale
                    cv2.rectangle(
                        frame,
                        (int(cx1 + bx1), int(cy1 + by1)),
                        (int(cx1 + bx2), int(cy1 + by2)),
                        (0, 165, 255), 2
                    )
                    break

            if using_phone:
                alerts.append("BBS Violation: Person Using Mobile Phone")

        # --- DRAW PERSON BOX & STATUS ---
        is_violation = (helmet_status == "NO HELMET") or using_phone
        box_color = (0, 0, 255) if is_violation else (0, 220, 0)
        cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)

        tags = []
        if helmet_status:
            tags.append(helmet_status)
        if cfg["mod_bbs"]:
            tags.append("USING MOBILE" if using_phone else "NO MOBILE")

        label_text = " | ".join(tags) if tags else "PERSON"
        cv2.putText(frame, label_text, (px1, max(20, py1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)

    # ==========================================================
    # 4. POSE ESTIMATION (Ergonomics, Man-Down & Face Blur)
    # ==========================================================
    if cfg["mod_ergo"] or cfg["mod_bbs"] or cfg["blur_faces"]:
        pose_results = pose_model(frame, conf=0.4, verbose=False)[0]
        if pose_results.keypoints is not None:
            for kp in pose_results.keypoints.data:
                kp = kp.cpu().numpy()
                if len(kp) < 13:
                    continue

                if cfg["blur_faces"]:
                    face_pts = kp[0:5]
                    valid_pts = face_pts[face_pts[:, 2] > 0.3]
                    if len(valid_pts) >= 2:
                        fx1 = max(0, int(np.min(valid_pts[:, 0]) - 25))
                        fy1 = max(0, int(np.min(valid_pts[:, 1]) - 30))
                        fx2 = min(w, int(np.max(valid_pts[:, 0]) + 25))
                        fy2 = min(h, int(np.max(valid_pts[:, 1]) + 25))
                        if fx2 > fx1 and fy2 > fy1:
                            frame[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(frame[fy1:fy2, fx1:fx2], (51, 51), 30)

                if kp[5][2] > 0.3 and kp[6][2] > 0.3 and kp[11][2] > 0.3 and kp[12][2] > 0.3:
                    sh_x, sh_y = (kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2
                    hip_x, hip_y = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
                    angle = math.degrees(math.atan2(abs(sh_x - hip_x), abs(sh_y - hip_y) + 1e-6))

                    line_color = (0, 255, 0)
                    if cfg["mod_bbs"] and angle > 68:
                        line_color = (0, 0, 255)
                        alerts.append("EMERGENCY: Man-Down / Fall Detected!")
                        cv2.putText(frame, "MAN-DOWN ALERT!", (int(sh_x), int(sh_y) - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                    elif cfg["mod_ergo"] and angle > 42:
                        line_color = (0, 165, 255)
                        alerts.append(f"Ergonomics Risk: High Spine Bend ({int(angle)} deg)")
                        cv2.putText(frame, f"BAD POSTURE ({int(angle)} deg)", (int(sh_x), int(sh_y) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                    cv2.line(frame, (int(sh_x), int(sh_y)), (int(hip_x), int(hip_y)), line_color, 3)

    # ==========================================================
    # 5. OPTIONAL CUSTOM UPLOADED MODEL
    # ==========================================================
    if cfg["custom_model"] is not None:
        c_res = cfg["custom_model"](frame, conf=0.35, verbose=False)[0]
        frame = c_res.plot()
        for box in c_res.boxes:
            cname = cfg["custom_model"].names[int(box.cls[0])]
            if "fire" in cname.lower():
                fire_detected = True
            if "no" in cname.lower() or "fire" in cname.lower() or "smoke" in cname.lower():
                alerts.append(f"Custom AI Alert: {cname}")

    return frame, list(set(alerts)), fire_detected

current_cfg = {
    "mod_ppe": mod_ppe,
    "mod_fire": mod_fire,
    "mod_ergo": mod_ergo,
    "mod_bbs": mod_bbs,
    "long_range_mode": long_range_mode,
    "blur_faces": blur_faces,
    "custom_model": custom_model,
}

if "alert_logs" not in st.session_state:
    st.session_state.alert_logs = []

# --- MAIN UI LAYOUT ---
col1, col2 = st.columns([2.2, 1])

# --- MODE 1: LIVE BROWSER VIDEO (LAPTOP / WEBCAM) ---
if input_mode == "Live Browser Video (Laptop / Webcam)":
    class SafetyVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.cfg = current_cfg
            self.latest_alerts = []
            self.fire_active = False

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img = cv2.resize(img, (960, 540))
            annotated, alerts, fire_detected = process_frame(img, self.cfg)
            with self.lock:
                self.latest_alerts = alerts
                self.fire_active = fire_detected
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    rtc_config = RTCConfiguration({
        "iceServers": [
            {"urls": ["stun:stun.relay.metered.ca:80"]},
            {
                "urls": [
                    "turn:global.relay.metered.ca:80",
                    "turn:global.relay.metered.ca:80?transport=tcp",
                    "turn:global.relay.metered.ca:443",
                    "turns:global.relay.metered.ca:443?transport=tcp",
                ],
                "username": "767c6fe409266e9c694f245c",
                "credential": "4iYknJRvs5gXAdtR",
            },
        ]
    })

    with col1:
        ctx = webrtc_streamer(
            key="safety-live-cam",
            video_processor_factory=SafetyVideoProcessor,
            rtc_configuration=rtc_config,
            media_stream_constraints={"video": {"width": 960, "height": 540}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.cfg = current_cfg

    with col2:
        st.subheader("🚨 Live Safety Alerts")

        @st.fragment(run_every=1)
        def live_alert_panel():
            sound_box = st.empty()
            if ctx.state.playing and ctx.video_processor:
                with ctx.video_processor.lock:
                    alerts = list(ctx.video_processor.latest_alerts)
                    fire_on = ctx.video_processor.fire_active

                other_on = len(alerts) > 0 and not fire_on

                if fire_on:
                    st.error("🔥 FIRE ALARM ACTIVE!\n\n" + "\n".join(f"• {a}" for a in alerts))
                elif alerts:
                    st.warning("⚠️ " + " | ".join(alerts))
                else:
                    st.success("✅ All Monitored Safety Parameters Normal")

                update_alarm_effects(sound_box, fire_on, other_on, enable_sound)

                if alerts:
                    now_str = datetime.now().strftime("%H:%M:%S")
                    for a in alerts:
                        st.session_state.alert_logs.insert(0, {"Time": now_str, "Violation / Hazard": a})
                    st.session_state.alert_logs = st.session_state.alert_logs[:20]

                if st.session_state.alert_logs:
                    st.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)
            else:
                st.info("Click **START** on the video feed to begin live monitoring.")
                update_alarm_effects(sound_box, False, False, False)

        live_alert_panel()

# --- HELPER FOR VIDEO FILE / RTSP ---
def run_video_stream(cap, video_placeholder, alert_banner, log_placeholder, sound_placeholder):
    stop_btn = st.button("⏹️ Stop Detection")

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (960, 540))
        annotated, alerts, fire_detected = process_frame(frame, current_cfg)

        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        if fire_detected:
            alert_banner.error("🔥 " + " | ".join(alerts))
        elif alerts:
            alert_banner.warning("⚠️ " + " | ".join(alerts))
        else:
            alert_banner.success("✅ All Monitored Safety Parameters Normal")

        update_alarm_effects(sound_placeholder, fire_detected, len(alerts) > 0 and not fire_detected, enable_sound)

        if alerts:
            for a in alerts:
                st.session_state.alert_logs.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Violation / Hazard": a
                })
            st.session_state.alert_logs = st.session_state.alert_logs[:20]

        if st.session_state.alert_logs:
            log_placeholder.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)

    update_alarm_effects(sound_placeholder, False, False, False)
    cap.release()

# --- MODE 2: UPLOAD VIDEO CLIP ---
if input_mode == "Upload Video Clip":
    with col1:
        uploaded_video = st.file_uploader("Upload Plant CCTV / Safety Clip", type=["mp4", "avi", "mov"])
        video_placeholder = st.empty()
    with col2:
        st.subheader("🚨 Live Safety Alerts")
        alert_banner = st.empty()
        log_placeholder = st.empty()
        sound_placeholder = st.empty()

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        if st.button("▶️ Start AI Safety Analysis"):
            cap = cv2.VideoCapture(tfile.name)
            run_video_stream(cap, video_placeholder, alert_banner, log_placeholder, sound_placeholder)

# --- MODE 3: LIVE CAMERA / CCTV (LOCAL OR RTSP) ---
elif input_mode == "Live Camera / CCTV (Local or RTSP)":
    with col1:
        st.info("Use `0` for your local laptop webcam, or paste a CCTV URL like `rtsp://user:pass@192.168.1.50:554/stream1`. (Requires running locally on the same network as the camera.)")
        cam_source = st.text_input("Camera Index or RTSP URL", value="0")
        video_placeholder = st.empty()
    with col2:
        st.subheader("🚨 Live Safety Alerts")
        alert_banner = st.empty()
        log_placeholder = st.empty()
        sound_placeholder = st.empty()

    if st.button("▶️ Connect & Start Monitoring"):
        src = int(cam_source) if cam_source.isdigit() else cam_source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            st.error("Could not open camera/RTSP stream. Make sure you are running locally and the URL is reachable.")
        else:
            run_video_stream(cap, video_placeholder, alert_banner, log_placeholder, sound_placeholder)

# --- MODE 4: BROWSER CAMERA SNAPSHOT ---
elif input_mode == "Browser Camera Snapshot":
    with col1:
        img_file = st.camera_input("Capture Frame from Webcam / Mobile Camera")
        video_placeholder = st.empty()
    with col2:
        st.subheader("🚨 Live Safety Alerts")
        alert_banner = st.empty()
        log_placeholder = st.empty()
        sound_placeholder = st.empty()

    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        frame = cv2.resize(frame, (960, 540))
        annotated, alerts, fire_detected = process_frame(frame, current_cfg)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        if fire_detected:
            alert_banner.error("🔥 " + " | ".join(alerts))
        elif alerts:
            alert_banner.warning("⚠️ " + " | ".join(alerts))
        else:
            alert_banner.success("✅ Safe — No Hazards Detected")

        update_alarm_effects(sound_placeholder, fire_detected, len(alerts) > 0 and not fire_detected, enable_sound)
