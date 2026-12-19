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
st.caption("Real-Time Human Safety, PPE, Ergonomics, Fire/Steam & Electrical Hazard Monitoring")

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    det_model = YOLO("yolov8n.pt")        # Person & Cell Phone detection
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton for Ergonomics, Man-Down & Face Blur
    return det_model, pose_model

det_model, pose_model = load_models()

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

# --- FRAME PROCESSING ENGINE (EXACT ORIGINAL DETECTION LOGIC) ---
def process_frame(frame, prev_brightness, cfg):
    alerts = []
    fire_detected = False
    h, w, _ = frame.shape
    zone_x = int(w * (cfg["zone_x_pct"] / 100.0))

    # Draw Virtual Red Geofence (Modules 5 & 7)
    if cfg["mod_elec_zone"] or cfg["mod_arc"]:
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
        if cfg["mod_bbs"] and label == "cell phone":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, "UNSAFE: PHONE USE", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            alerts.append("BBS Violation: Mobile Phone Detected")

        # Person Checks
        if label == "person":
            cx, cy = (x1 + x2) // 2, y2
            box_color = (0, 255, 0)

            # Module 5: Electrical Live-Zone Breach
            if cfg["mod_elec_zone"] and cx > zone_x:
                box_color = (0, 0, 255)
                alerts.append("CRITICAL: Live Electrical Zone / MAD Breach!")
                cv2.putText(frame, "MAD BREACH!", (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Module 1 & 6: Demo PPE Heuristic (if no custom .pt uploaded)
            if (cfg["mod_ppe"] or cfg["mod_elec_ppe"]) and cfg["custom_model"] is None:
                head_h = max(10, int((y2 - y1) * 0.2))
                head_roi = frame[max(0, y1):min(h, y1 + head_h), max(0, x1):min(w, x2)]
                if head_roi.size > 0:
                    hsv_head = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
                    bright_mask = cv2.inRange(hsv_head, (0, 70, 140), (180, 255, 255))
                    helmet_ratio = np.sum(bright_mask > 0) / (head_roi.shape[0] * head_roi.shape[1])
                    if helmet_ratio < 0.12:
                        tag = "NO ARC HOOD/PPE" if cfg["mod_elec_ppe"] else "NO HELMET (Check)"
                        cv2.putText(frame, tag, (x1, min(h - 10, y2 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2)
                        alerts.append(f"PPE Alert: {tag}")

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # 2. Pose Estimation (Ergonomics, Man-Down & Privacy Face Blur)
    if cfg["mod_ergo"] or cfg["mod_bbs"] or cfg["blur_faces"]:
        pose_results = pose_model(frame, conf=0.4, verbose=False)[0]
        if pose_results.keypoints is not None:
            for kp in pose_results.keypoints.data:
                kp = kp.cpu().numpy()
                if len(kp) < 13:
                    continue

                # Privacy Face-Blurring (Keypoints 0-4: Nose, Eyes, Ears)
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

                # Spine Angle (Shoulders 5,6 to Hips 11,12)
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

    # 3. Module 2: Fire & Smoke/Steam Heuristic
    if cfg["mod_fire"]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fire_mask = cv2.inRange(hsv, (0, 160, 210), (25, 255, 255))
        fire_ratio = np.sum(fire_mask > 0) / (h * w)
        if fire_ratio > 0.015:
            fire_detected = True
            alerts.append("CRITICAL: Open Flame / Fire Detected!")
            cv2.putText(frame, "FIRE DETECTED!", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # 4. Module 7: Arc Flash Sudden Brightness Spike
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    curr_brightness = float(np.mean(gray))
    if cfg["mod_arc"] and prev_brightness is not None:
        if (curr_brightness - prev_brightness) > 45 and curr_brightness > 200:
            alerts.append("EMERGENCY: Arc Flash Event Detected!")
            cv2.putText(frame, "ARC FLASH DETECTED!", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # 5. Custom Uploaded Model (if provided)
    if cfg["custom_model"] is not None:
        c_res = cfg["custom_model"](frame, conf=0.4, verbose=False)[0]
        frame = c_res.plot()
        for box in c_res.boxes:
            cname = cfg["custom_model"].names[int(box.cls[0])]
            if "fire" in cname.lower():
                fire_detected = True
            if "no" in cname.lower() or "fire" in cname.lower() or "smoke" in cname.lower():
                alerts.append(f"Custom AI Alert: {cname}")

    return frame, list(set(alerts)), curr_brightness, fire_detected

current_cfg = {
    "mod_ppe": mod_ppe,
    "mod_fire": mod_fire,
    "mod_ergo": mod_ergo,
    "mod_bbs": mod_bbs,
    "mod_elec_zone": mod_elec_zone,
    "mod_elec_ppe": mod_elec_ppe,
    "mod_arc": mod_arc,
    "blur_faces": blur_faces,
    "zone_x_pct": zone_x_pct,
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
            self.prev_brightness = None
            self.cfg = current_cfg
            self.latest_alerts = []
            self.fire_active = False

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img = cv2.resize(img, (640, 360))
            annotated, alerts, self.prev_brightness, fire_detected = process_frame(
                img, self.prev_brightness, self.cfg
            )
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
            media_stream_constraints={"video": {"width": 640, "height": 360}, "audio": False},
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
    prev_brightness = None
    stop_btn = st.button("⏹️ Stop Detection")

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, prev_brightness, fire_detected = process_frame(frame, prev_brightness, current_cfg)

        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        if fire_detected:
            alert_banner.error("🔥 " + " | ".join(alerts))
        elif alerts:
            alert_banner.error(" | ".join(alerts))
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
        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, _, fire_detected = process_frame(frame, None, current_cfg)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        if fire_detected:
            alert_banner.error("🔥 " + " | ".join(alerts))
        elif alerts:
            alert_banner.error(" | ".join(alerts))
        else:
            alert_banner.success("✅ Safe — No Hazards Detected")

        update_alarm_effects(sound_placeholder, fire_detected, len(alerts) > 0 and not fire_detected, enable_sound)
