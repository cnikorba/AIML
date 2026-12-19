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
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="AI/ML Power Plant Safety Camera",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI/ML Edge Vision Safety Camera System")
st.caption("Real-Time Human Safety, PPE, Ergonomics, BBS, Fire/Steam & Electrical Hazard Monitoring")

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    det_model = YOLO("yolov8n.pt")        # Person, Phone, Food/Drink
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton for Ergonomics, Sleepy, Sleeping, Smoking
    return det_model, pose_model

det_model, pose_model = load_models()

# Food & drink COCO labels for Eating detection
FOOD_ITEMS = {"bottle", "cup", "banana", "apple", "sandwich", "orange", "donut", "cake", "pizza", "bowl", "fork", "spoon"}

# --- BROWSER SOUND ALARM (WEB AUDIO API) ---
def play_alarm_sound(sound_placeholder):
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
    [
        "Live Browser Video (Webcam / Mobile)",
        "Browser Camera Snapshot (Photo)",
        "Upload Video Clip",
        "Live CCTV / RTSP (Local PC)"
    ]
)

st.sidebar.header("2. Active Safety Modules")
mod_ppe = st.sidebar.checkbox("1. General PPE (Helmet/Vest)", value=True)
mod_fire = st.sidebar.checkbox("2. Fire, Smoke & Steam Leak", value=True)
mod_ergo = st.sidebar.checkbox("3. Ergonomics (Spine Bend)", value=True)
mod_bbs = st.sidebar.checkbox("4. Behavior Safety (Mobile, Sleepy/Sleeping, Smoking, Eating)", value=True)
mod_elec_zone = st.sidebar.checkbox("5. Electrical Live-Zone Geofence", value=True)
mod_elec_ppe = st.sidebar.checkbox("6. Electrical PPE Gate Check", value=False)
mod_arc = st.sidebar.checkbox("7. Arc Flash Protection", value=True)

st.sidebar.header("3. Alarm Settings")
enable_sound = st.sidebar.checkbox("🔊 Enable Sound Alarm", value=True)
zone_x_pct = st.sidebar.slider("Live Zone / Arc Boundary X (%)", 50, 90, 65)

st.sidebar.header("4. Optional Custom Model")
custom_model_file = st.sidebar.file_uploader("Upload Custom PPE/Smoking/Fire (.pt)", type=["pt"])
custom_model = None
if custom_model_file is not None:
    tfile_m = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    tfile_m.write(custom_model_file.read())
    custom_model = YOLO(tfile_m.name)
    st.sidebar.success("Custom model loaded!")

# --- FRAME PROCESSING ENGINE ---
def process_frame(frame, prev_brightness, cfg):
    alerts = []
    h, w, _ = frame.shape
    zone_x = int(w * (cfg["zone_x_pct"] / 100.0))

    # Draw Virtual Red Geofence (Modules 5 & 7)
    if cfg["mod_elec_zone"] or cfg["mod_arc"]:
        overlay = frame.copy()
        cv2.rectangle(overlay, (zone_x, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        cv2.line(frame, (zone_x, 0), (zone_x, h), (0, 0, 255), 3)
        cv2.putText(frame, "LIVE / ARC-FLASH BOUNDARY", (zone_x + 10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    # 1. Object Detection (Persons, Cell Phones, Eating/Drinking)
    det_results = det_model(frame, conf=0.4, verbose=False)[0]
    for box in det_results.boxes:
        cls_id = int(box.cls[0])
        label = det_model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Module 4: BBS - Cell Phone Usage
        if cfg["mod_bbs"] and label == "cell phone":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, "BBS: USING MOBILE", (x1, max(45, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            alerts.append("BBS: Using Mobile Phone")

        # Module 4: BBS - Eating / Drinking
        if cfg["mod_bbs"] and label in FOOD_ITEMS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(frame, f"BBS: EATING ({label})", (x1, max(45, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 140, 0), 2)
            alerts.append(f"BBS: Eating/Drinking ({label})")

        # Person Checks
        if label == "person":
            cx, cy = (x1 + x2) // 2, y2
            box_color = (0, 255, 0)

            # Module 5: Electrical Live-Zone Breach
            if cfg["mod_elec_zone"] and cx > zone_x:
                box_color = (0, 0, 255)
                alerts.append("CRITICAL: Live Zone / MAD Breach!")
                cv2.putText(frame, "MAD BREACH!", (x1, max(45, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            # Module 1 & 6: Demo PPE Heuristic (if no custom .pt uploaded)
            if (cfg["mod_ppe"] or cfg["mod_elec_ppe"]) and cfg["custom_model"] is None:
                head_h = max(10, int((y2 - y1) * 0.2))
                head_roi = frame[max(0, y1):min(h, y1 + head_h), max(0, x1):min(w, x2)]
                if head_roi.size > 0:
                    hsv_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
                    bright_mask = cv2.inRange(hsv_head, (0, 70, 140), (180, 255, 255))
                    helmet_ratio = np.sum(bright_mask > 0) / (head_roi.shape[0] * head_roi.shape[1])
                    if helmet_ratio < 0.12:
                        tag = "NO ARC HOOD/PPE" if cfg["mod_elec_ppe"] else "NO HELMET"
                        cv2.putText(frame, tag, (x1, min(h - 10, y2 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)
                        alerts.append(f"PPE Alert: {tag}")

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # 2. Pose Estimation (Ergonomics, Sleepy, Sleeping, Smoking — NO Face Blurring)
    if cfg["mod_ergo"] or cfg["mod_bbs"]:
        pose_results = pose_model(frame, conf=0.4, verbose=False)[0]
        if pose_results.keypoints is not None:
            for kp in pose_results.keypoints.data:
                kp = kp.cpu().numpy()
                if len(kp) < 13:
                    continue

                # Shoulders (5,6) and Hips (11,12)
                if kp[5][2] > 0.3 and kp[6][2] > 0.3 and kp[11][2] > 0.3 and kp[12][2] > 0.3:
                    sh_x, sh_y = (kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2
                    hip_x, hip_y = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
                    torso_len = math.hypot(sh_x - hip_x, sh_y - hip_y) + 1e-6
                    angle = math.degrees(math.atan2(abs(sh_x - hip_x), abs(sh_y - hip_y) + 1e-6))

                    line_color = (0, 255, 0)
                    # Sleeping / Lying Down / Man-Down
                    if cfg["mod_bbs"] and angle > 68:
                        line_color = (0, 0, 255)
                        alerts.append("BBS EMERGENCY: Sleeping / Man-Down!")
                        cv2.putText(frame, "SLEEPING / MAN-DOWN!", (int(sh_x), max(45, int(sh_y) - 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                    # Ergonomics Spine Bend
                    elif cfg["mod_ergo"] and angle > 42:
                        line_color = (0, 165, 255)
                        alerts.append(f"Ergonomics: High Spine Bend ({int(angle)} deg)")
                        cv2.putText(frame, f"BAD POSTURE ({int(angle)} deg)", (int(sh_x), max(45, int(sh_y) - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                    cv2.line(frame, (int(sh_x), int(sh_y)), (int(hip_x), int(hip_y)), line_color, 3)

                    # Sleepy / Nodding Off (Nose drops down near or below shoulder line)
                    if cfg["mod_bbs"] and kp[0][2] > 0.3 and angle <= 42:
                        nose_x, nose_y = kp[0][0], kp[0][1]
                        if (sh_y - nose_y) < (torso_len * 0.12):
                            alerts.append("BBS: Sleepy / Drowsy Posture")
                            cv2.putText(frame, "SLEEPY / NODDING OFF", (int(nose_x) - 40, max(45, int(nose_y) - 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                # Cigarette / Smoking Heuristic (Wrist 9 or 10 held right near Nose/Mouth 0)
                if cfg["mod_bbs"] and kp[0][2] > 0.3:
                    nose_x, nose_y = kp[0][0], kp[0][1]
                    for wrist_idx in (9, 10):
                        if kp[wrist_idx][2] > 0.3:
                            wx, wy = kp[wrist_idx][0], kp[wrist_idx][1]
                            dist = math.hypot(wx - nose_x, wy - nose_y)
                            if dist < 45:
                                alerts.append("BBS: Possible Smoking / Hand-to-Mouth")
                                cv2.putText(frame, "CHECK: SMOKING / CIGARETTE", (int(nose_x) - 40, min(h - 10, int(nose_y) + 25)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)
                                break

# 3. Module 2: Fire & Flame Detection (Sensitive enough for lighter / demo clips)
    if cfg["mod_fire"]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Detect bright orange/yellow/red flame pixels
        fire_mask = cv2.inRange(hsv, (0, 100, 220), (35, 255, 255))
        fire_mask = cv2.dilate(fire_mask, None, iterations=2)
        contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        fire_found = False
        for cnt in contours:
            if cv2.contourArea(cnt) > 400:  # Triggers even on a small lighter flame
                fx, fy, fw, fh = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 0, 255), 2)
                cv2.putText(frame, "FIRE!", (fx, max(45, fy - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                fire_found = True

        if fire_found:
            alerts.append("CRITICAL: Open Flame / Fire Detected!")
    # 4. Module 7: Arc Flash Sudden Brightness Spike
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    curr_brightness = float(np.mean(gray))
    if cfg["mod_arc"] and prev_brightness is not None:
        if (curr_brightness - prev_brightness) > 45 and curr_brightness > 200:
            alerts.append("EMERGENCY: Arc Flash Event Detected!")

    # 5. Custom Uploaded Model (if provided)
    if cfg["custom_model"] is not None:
        c_res = cfg["custom_model"](frame, conf=0.4, verbose=False)[0]
        frame = c_res.plot()
        for box in c_res.boxes:
            cname = cfg["custom_model"].names[int(box.cls[0])]
            if any(k in cname.lower() for k in ["no", "fire", "smoke", "cigarette", "sleep", "phone", "eat"]):
                alerts.append(f"Custom AI Alert: {cname}")

    alerts = list(set(alerts))

    # Draw Top Status Bar Directly on Frame (Visible in Live Video)
    if alerts:
        cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 200), -1)
        banner_text = "ALERT: " + " | ".join(alerts)[:85]
        cv2.putText(frame, banner_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        cv2.rectangle(frame, (0, 0), (w, 34), (0, 150, 0), -1)
        cv2.putText(frame, "STATUS: ALL SAFETY PARAMETERS NORMAL", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return frame, alerts, curr_brightness

current_cfg = {
    "mod_ppe": mod_ppe,
    "mod_fire": mod_fire,
    "mod_ergo": mod_ergo,
    "mod_bbs": mod_bbs,
    "mod_elec_zone": mod_elec_zone,
    "mod_elec_ppe": mod_elec_ppe,
    "mod_arc": mod_arc,
    "zone_x_pct": zone_x_pct,
    "custom_model": custom_model,
}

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

# --- MODE 1: LIVE BROWSER VIDEO (WEBRTC) ---
if input_mode == "Live Browser Video (Webcam / Mobile)":
    st.info("Click **START** below and allow camera permission. If your corporate/plant Wi-Fi blocks live WebRTC video, use **Browser Camera Snapshot (Photo)** or **Upload Video Clip**.")

    class SafetyVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.prev_brightness = None
            self.cfg = current_cfg

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img = cv2.resize(img, (640, 360))
            annotated, _, self.prev_brightness = process_frame(img, self.prev_brightness, self.cfg)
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
            media_stream_constraints={"video": {"width": 640, "height": 360}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.cfg = current_cfg

# --- MODE 2: BROWSER CAMERA SNAPSHOT (PHOTO) ---
elif input_mode == "Browser Camera Snapshot (Photo)":
    with col1:
        img_file = st.camera_input("Capture Photo from Webcam / Mobile Camera")
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, _ = process_frame(frame, None, current_cfg)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        if alerts:
            alert_banner.error(" | ".join(alerts))
            if enable_sound:
                play_alarm_sound(sound_placeholder)
            for a in alerts:
                st.session_state.alert_logs.insert(0, {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Violation / Hazard": a
                })
            st.session_state.alert_logs = st.session_state.alert_logs[:20]
        else:
            alert_banner.success("✅ Safe — No Hazards Detected")

        if st.session_state.alert_logs:
            log_placeholder.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)

# --- HELPER FOR VIDEO FILE / RTSP ---
def run_video_stream(cap):
    prev_brightness = None
    last_alarm_time = 0
    stop_btn = st.button("⏹️ Stop Detection")

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, prev_brightness = process_frame(frame, prev_brightness, current_cfg)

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

# --- MODE 3: UPLOAD VIDEO CLIP ---
if input_mode == "Upload Video Clip":
    uploaded_video = st.file_uploader("Upload Plant CCTV / Safety Clip", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        if st.button("▶️ Start AI Safety Analysis"):
            cap = cv2.VideoCapture(tfile.name)
            run_video_stream(cap)

# --- MODE 4: LIVE CCTV / RTSP (LOCAL PC) ---
elif input_mode == "Live CCTV / RTSP (Local PC)":
    st.info("Use `0` for your local laptop webcam, or paste a CCTV URL like `rtsp://user:pass@192.168.1.50:554/stream1`.")
    cam_source = st.text_input("Camera Index or RTSP URL", value="0")
    if st.button("▶️ Connect & Start Monitoring"):
        src = int(cam_source) if cam_source.isdigit() else cam_source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            st.error("Could not open camera/RTSP stream. Make sure you are running locally and the URL is reachable.")
        else:
            run_video_stream(cap)
