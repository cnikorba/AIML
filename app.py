import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import math
import time
from datetime import datetime
from ultralytics import YOLO
import streamlit.components.v1 as components

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI/ML Power Plant Safety Camera",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI/ML Edge Vision Safety Camera System")
st.caption("Real-Time Human Safety, PPE, Ergonomics, Fire/Steam & Electrical Hazard Monitoring")

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    det_model = YOLO("yolov8n.pt")        # Person & Cell Phone detection
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton for Ergonomics, Man-Down & Face Blur
    return det_model, pose_model

det_model, pose_model = load_models()

# --- BROWSER SOUND ALARM (WEB AUDIO API) ---
def play_alarm_sound(sound_placeholder):
    # Plays a dual-tone industrial alarm directly in the user's browser
    alarm_js = f"""
    <script>
    (function() {{
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(880, ctx.currentTime);
        osc.frequency.setValueAtTime(660, ctx.currentTime + 0.25);
        osc.frequency.setValueAtTime(880, ctx.currentTime + 0.50);
        gain.gain.setValueAtTime(0.25, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.75);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start();
        osc.stop(ctx.currentTime + 0.75);
    }})();
    </script>
    <!-- {time.time()} -->
    """
    with sound_placeholder:
        components.html(alarm_js, height=0, width=0)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Input Source")
input_mode = st.sidebar.radio(
    "Select Feed:",
    ["Upload Video Clip", "Live Camera / CCTV (Local or RTSP)", "Browser Camera Snapshot"]
)

st.sidebar.header("2. Active Safety Modules")
mod_ppe = st.sidebar.checkbox("1. General PPE (Helmet/Vest)", value=True)
mod_fire = st.sidebar.checkbox("2. Fire, Smoke & Steam Leak", value=True)
mod_ergo = st.sidebar.checkbox("3. Ergonomics (Spine Bend)", value=True)
mod_bbs = st.sidebar.checkbox("4. Behavior Safety (Phone / Man-Down)", value=True)
mod_elec_zone = st.sidebar.checkbox("5. Electrical Live-Zone Geofence", value=True)
mod_elec_ppe = st.sidebar.checkbox("6. Electrical PPE Gate Check", value=False)
mod_arc = st.sidebar.checkbox("7. Arc Flash Protection", value=True)

st.sidebar.header("3. Privacy & Alarm Settings")
blur_faces = st.sidebar.checkbox("Privacy Face-Blurring", value=True)
enable_sound = st.sidebar.checkbox("🔊 Enable Sound Alarm", value=True)
zone_x_pct = st.sidebar.slider("Live Zone / Arc Boundary X (%)", 50, 90, 65)

st.sidebar.header("4. Optional Custom Model")
custom_model_file = st.sidebar.file_uploader("Upload Custom PPE/Fire (.pt)", type=["pt"])
custom_model = None
if custom_model_file is not None:
    tfile_m = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    tfile_m.write(custom_model_file.read())
    custom_model = YOLO(tfile_m.name)
    st.sidebar.success("Custom model loaded!")

# --- FRAME PROCESSING ENGINE ---
def process_frame(frame, prev_brightness):
    alerts = []
    h, w, _ = frame.shape
    zone_x = int(w * (zone_x_pct / 100.0))

    # Draw Virtual Red Geofence (Modules 5 & 7)
    if mod_elec_zone or mod_arc:
        overlay = frame.copy()
        cv2.rectangle(overlay, (zone_x, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        cv2.line(frame, (zone_x, 0), (zone_x, h), (0, 0, 255), 3)
        cv2.putText(frame, "LIVE / ARC-FLASH BOUNDARY", (zone_x + 10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    # 1. Object Detection (Persons & Cell Phones)
    det_results = det_model(frame, conf=0.4, verbose=False)[0]
    for box in det_results.boxes:
        cls_id = int(box.cls[0])
        label = det_model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Module 4: BBS - Cell Phone Usage
        if mod_bbs and label == "cell phone":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, "UNSAFE: PHONE USE", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            alerts.append("BBS Violation: Mobile Phone Detected")

        # Person Checks
        if label == "person":
            cx, cy = (x1 + x2) // 2, y2
            box_color = (0, 255, 0)

            # Module 5: Electrical Live-Zone Breach
            if mod_elec_zone and cx > zone_x:
                box_color = (0, 0, 255)
                alerts.append("CRITICAL: Live Electrical Zone / MAD Breach!")
                cv2.putText(frame, "MAD BREACH!", (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Module 1 & 6: Demo PPE Heuristic (if no custom .pt uploaded)
            if (mod_ppe or mod_elec_ppe) and custom_model is None:
                head_h = max(10, int((y2 - y1) * 0.2))
                head_roi = frame[max(0, y1):min(h, y1 + head_h), max(0, x1):min(w, x2)]
                if head_roi.size > 0:
                    hsv_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
                    # Check for bright safety helmet colors (yellow/white/orange/blue)
                    bright_mask = cv2.inRange(hsv_head, (0, 70, 140), (180, 255, 255))
                    helmet_ratio = np.sum(bright_mask > 0) / (head_roi.shape[0] * head_roi.shape[1])
                    if helmet_ratio < 0.12:
                        tag = "NO ARC HOOD/PPE" if mod_elec_ppe else "NO HELMET (Check)"
                        cv2.putText(frame, tag, (x1, min(h - 10, y2 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)
                        alerts.append(f"PPE Alert: {tag}")

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # 2. Pose Estimation (Ergonomics, Man-Down & Privacy Face Blur)
    if mod_ergo or mod_bbs or blur_faces:
        pose_results = pose_model(frame, conf=0.4, verbose=False)[0]
        if pose_results.keypoints is not None:
            for kp in pose_results.keypoints.data:
                kp = kp.cpu().numpy()
                if len(kp) < 13:
                    continue

                # Privacy Face-Blurring (Keypoints 0-4: Nose, Eyes, Ears)
                if blur_faces:
                    face_pts = kp[0:5]
                    valid_pts = face_pts[face_pts[:, 2] > 0.3]
                    if len(valid_pts) >= 2:
                        fx1 = max(0, int(np.min(valid_pts[:, 0]) - 25))
                        fy1 = max(0, int(np.min(valid_pts[:, 1]) - 30))
                        fx2 = min(w, int(np.max(valid_pts[:, 0]) + 25))
                        fy2 = min(h, int(np.max(valid_pts[:, 1]) + 25))
                        if fx2 > fx1 and fy2 > fy1:
                            frame[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(frame[fy1:fy2, fx1:fx2], (51, 51), 30)

                # Spine Angle (Shoulders 5,6 to Hips 11,12)
                if kp[5][2] > 0.3 and kp[6][2] > 0.3 and kp[11][2] > 0.3 and kp[12][2] > 0.3:
                    sh_x, sh_y = (kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2
                    hip_x, hip_y = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
                    angle = math.degrees(math.atan2(abs(sh_x - hip_x), abs(sh_y - hip_y) + 1e-6))

                    line_color = (0, 255, 0)
                    if mod_bbs and angle > 68:
                        line_color = (0, 0, 255)
                        alerts.append("EMERGENCY: Man-Down / Fall Detected!")
                        cv2.putText(frame, "MAN-DOWN ALERT!", (int(sh_x), int(sh_y) - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                    elif mod_ergo and angle > 42:
                        line_color = (0, 165, 255)
                        alerts.append(f"Ergonomics Risk: High Spine Bend ({int(angle)} deg)")
                        cv2.putText(frame, f"BAD POSTURE ({int(angle)} deg)", (int(sh_x), int(sh_y) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                    cv2.line(frame, (int(sh_x), int(sh_y)), (int(hip_x), int(hip_y)), line_color, 3)

    # 3. Module 2: Fire & Smoke/Steam Heuristic
    if mod_fire:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fire_mask = cv2.inRange(hsv, (0, 160, 210), (25, 255, 255))
        fire_ratio = np.sum(fire_mask > 0) / (h * w)
        if fire_ratio > 0.015:
            alerts.append("CRITICAL: Open Flame / Fire Detected!")
            cv2.putText(frame, "FIRE DETECTED!", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # 4. Module 7: Arc Flash Sudden Brightness Spike
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    curr_brightness = float(np.mean(gray))
    if mod_arc and prev_brightness is not None:
        if (curr_brightness - prev_brightness) > 45 and curr_brightness > 200:
            alerts.append("EMERGENCY: Arc Flash Event Detected!")
            cv2.putText(frame, "ARC FLASH DETECTED!", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # 5. Custom Uploaded Model (if provided)
    if custom_model is not None:
        c_res = custom_model(frame, conf=0.4, verbose=False)[0]
        frame = c_res.plot()
        for box in c_res.boxes:
            cname = custom_model.names[int(box.cls[0])]
            if "no" in cname.lower() or "fire" in cname.lower() or "smoke" in cname.lower():
                alerts.append(f"Custom AI Alert: {cname}")

    return frame, list(set(alerts)), curr_brightness

# --- MAIN UI LAYOUT ---
col1, col2 = st.columns([2.2, 1])
with col1:
    video_placeholder = st.empty()
with col2:
    st.subheader("🚨 Live Safety Alerts")
    alert_banner = st.empty()
    log_placeholder = st.empty()
    sound_placeholder = st.empty()

if "alert_logs" not in st.session_state:
    st.session_state.alert_logs = []

# --- RUN BY INPUT MODE ---
def run_video_stream(cap):
    prev_brightness = None
    last_alarm_time = 0
    stop_btn = st.button("⏹️ Stop Detection")

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for fast CPU inference
        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, prev_brightness = process_frame(frame, prev_brightness)

        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        if alerts:
            alert_banner.error(" | ".join(alerts))
            now = time.time()
            if enable_sound and (now - last_alarm_time > 2.0):
                play_alarm_sound(sound_placeholder)
                last_alarm_time = now
            for a in alerts:
                st.session_state.alert_logs.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Violation / Hazard": a
                })
            st.session_state.alert_logs = st.session_state.alert_logs[:20]
        else:
            alert_banner.success("✅ All Monitored Safety Parameters Normal")

        if st.session_state.alert_logs:
            log_placeholder.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)

    cap.release()

if input_mode == "Upload Video Clip":
    uploaded_video = st.file_uploader("Upload Plant CCTV / Safety Clip", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        if st.button("▶️ Start AI Safety Analysis"):
            cap = cv2.VideoCapture(tfile.name)
            run_video_stream(cap)

elif input_mode == "Live Camera / CCTV (Local or RTSP)":
    st.info("Use `0` for your local laptop webcam, or paste a CCTV URL like `rtsp://user:pass@192.168.1.50:554/stream1`. (Requires running locally on the same network as the camera.)")
    cam_source = st.text_input("Camera Index or RTSP URL", value="0")
    if st.button("▶️ Connect & Start Monitoring"):
        src = int(cam_source) if cam_source.isdigit() else cam_source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            st.error("Could not open camera/RTSP stream. Make sure you are running locally and the URL is reachable.")
        else:
            run_video_stream(cap)

elif input_mode == "Browser Camera Snapshot":
    img_file = st.camera_input("Capture Frame from Webcam / Mobile Camera")
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, _ = process_frame(frame, None)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        if alerts:
            alert_banner.error(" | ".join(alerts))
            if enable_sound:
                play_alarm_sound(sound_placeholder)
        else:
            alert_banner.success("✅ Safe — No Hazards Detected")
