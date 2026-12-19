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
st.caption("Real-Time PPE, Fire/Flame, Ergonomics & Behavior-Based Safety (BBS) Monitoring")

# --- LOAD AI MODELS (CACHED) ---
@st.cache_resource
def load_models():
    det_model = YOLO("yolov8n.pt")        # Person, Phone, Food/Drink
    pose_model = YOLO("yolov8n-pose.pt")  # Skeleton for Helmet ROI, Sleeping, BBS, Ergonomics
    return det_model, pose_model

det_model, pose_model = load_models()

FOOD_ITEMS = {"bottle", "cup", "banana", "apple", "sandwich", "orange", "donut", "cake", "pizza", "bowl", "fork", "spoon"}

# --- BROWSER SOUND + BLINKING RED SCREEN CONTROLLER ---
def update_alarm_effects(sound_placeholder, fire_active, other_alert_active, enable_sound):
    js_code = f"""
    <script>
    (function() {{
        const w = window.parent || window;
        const doc = w.document;
        const fireOn = {"true" if fire_active else "false"};
        const otherOn = {"true" if other_alert_active else "false"};
        const soundEnabled = {"true" if enable_sound else "false"};

        // --- 1. BLINKING RED SCREEN OVERLAY (FOR FIRE) ---
        let overlay = doc.getElementById('fire-blink-overlay');
        if (fireOn) {{
            if (!overlay) {{
                overlay = doc.createElement('div');
                overlay.id = 'fire-blink-overlay';
                overlay.style.cssText = 'position:fixed;top:0;left:0;width:100vw;height:100vh;pointer-events:none;z-index:999999;box-sizing:border-box;border:14px solid red;background:rgba(255,0,0,0.22);';
                doc.body.appendChild(overlay);
                w._blinkInterval = w.setInterval(() => {{
                    if (overlay) {{
                        overlay.style.opacity = (overlay.style.opacity === '0') ? '1' : '0';
                    }}
                }}, 250);
            }}
        }} else {{
            if (w._blinkInterval) {{
                w.clearInterval(w._blinkInterval);
                w._blinkInterval = null;
            }}
            if (overlay) overlay.remove();
        }}

        // --- 2. AUDIO ALARMS ---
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

        // Long Continuous Buzz for Fire (Turns off ONLY when normal)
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
            // Short Buzz for Remaining Alarms
            if (otherOn) {{
                const now = Date.now();
                if (!w._lastShortBuzz || (now - w._lastShortBuzz > 1800)) {{
                    w._lastShortBuzz = now;
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'square';
                    osc.frequency.setValueAtTime(920, ctx.currentTime);
                    gain.gain.setValueAtTime(0.15, ctx.currentTime);
                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.25);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start();
                    osc.stop(ctx.currentTime + 0.25);
                }}
            }}
        }}
    }})();
    </script>
    <!-- {time.time()} -->
    """
    with sound_placeholder:
        components.html(js_code, height=0, width=0)

# --- HELPER: STRICT HELMET CHECK (REJECTS BLACK HAIR & WHITE WALLS) ---
def has_safety_helmet(roi):
    if roi is None or roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_px = roi.shape[0] * roi.shape[1]

    dark_hair_mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, 75))
    if (np.sum(dark_hair_mask > 0) / total_px) > 0.25:
        return False

    helmet_color_mask = cv2.inRange(hsv, (0, 90, 100), (180, 255, 255))
    return (np.sum(helmet_color_mask > 0) / total_px) > 0.28

# --- HELPER: HIGH-VIS VEST CHECK ---
def has_safety_vest(roi):
    if roi is None or roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    vest_mask = cv2.inRange(hsv, (5, 110, 130), (45, 255, 255))
    return (np.sum(vest_mask > 0) / (roi.shape[0] * roi.shape[1])) > 0.15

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
mod_helmet = st.sidebar.checkbox("1. Safety Helmet Detection", value=True)
mod_vest = st.sidebar.checkbox("2. High-Vis Safety Vest Check", value=False)
mod_fire = st.sidebar.checkbox("3. Fire & Open Flame Detection", value=True)
fire_sens = st.sidebar.slider("Fire Sensitivity (Lower = More Sensitive)", 1, 20, 3)
mod_ergo = st.sidebar.checkbox("4. Ergonomics (Spine Bend / Overhead Reach)", value=True)
mod_bbs = st.sidebar.checkbox("5. Behavior Safety (Sleeping, Sleepy, Mobile, Smoking, Eating)", value=True)
mod_crowd = st.sidebar.checkbox("6. Overcrowding Alert", value=True)
max_workers = st.sidebar.slider("Max Allowed Workers in Frame", 1, 10, 3)

st.sidebar.header("3. Alarm Settings")
enable_sound = st.sidebar.checkbox("🔊 Enable Sound Alarm", value=True)
st.sidebar.caption("Fire = Blinking Red Screen + Long Buzz | Other = Short Buzz")

st.sidebar.header("4. Optional Custom Model")
custom_model_file = st.sidebar.file_uploader("Upload Custom PPE/Smoking/Fire (.pt)", type=["pt"])
custom_model = None
if custom_model_file is not None:
    tfile_m = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    tfile_m.write(custom_model_file.read())
    custom_model = YOLO(tfile_m.name)
    st.sidebar.success("Custom model loaded!")

# --- FRAME PROCESSING ENGINE ---
def process_frame(frame, cfg):
    alerts = []
    fire_detected = False
    h, w, _ = frame.shape
    person_count = 0

    # 1. Object Detection (Persons, Cell Phones, Eating/Drinking)
    det_results = det_model(frame, conf=0.4, verbose=False)[0]
    for box in det_results.boxes:
        cls_id = int(box.cls[0])
        label = det_model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label == "person":
            person_count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

            if cfg["mod_vest"] and cfg["custom_model"] is None:
                ty1 = y1 + int((y2 - y1) * 0.28)
                ty2 = y1 + int((y2 - y1) * 0.68)
                torso_roi = frame[max(0, ty1):min(h, ty2), max(0, x1):min(w, x2)]
                if not has_safety_vest(torso_roi):
                    cv2.putText(frame, "NO SAFETY VEST", (x1, min(h - 10, y2 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2)
                    alerts.append("PPE Alert: No High-Vis Vest")

        elif cfg["mod_bbs"] and label == "cell phone":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(frame, "BBS: USING MOBILE", (x1, max(45, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            alerts.append("BBS: Using Mobile Phone")

        elif cfg["mod_bbs"] and label in FOOD_ITEMS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(frame, f"BBS: EATING ({label})", (x1, max(45, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 140, 0), 2)
            alerts.append(f"BBS: Eating/Drinking ({label})")

    if cfg["mod_crowd"] and person_count > cfg["max_workers"]:
        alerts.append(f"BBS: Overcrowding ({person_count} workers)")

    # 2. Pose Estimation (Strict Helmet Crown ROI, Sleeping, Sleepy, Smoking, Ergonomics)
    if cfg["mod_helmet"] or cfg["mod_ergo"] or cfg["mod_bbs"]:
        pose_results = pose_model(frame, conf=0.35, verbose=False)[0]
        if pose_results.keypoints is not None:
            for kp in pose_results.keypoints.data:
                kp = kp.cpu().numpy()
                if len(kp) < 13:
                    continue

                # A. Strict Helmet Check
                if cfg["mod_helmet"] and cfg["custom_model"] is None:
                    head_pts = kp[0:5]
                    valid_head = head_pts[head_pts[:, 2] > 0.3]
                    if len(valid_head) >= 2:
                        hx_min = int(np.min(valid_head[:, 0]))
                        hx_max = int(np.max(valid_head[:, 0]))
                        hy_min = int(np.min(valid_head[:, 1]))
                        head_w = max(35, hx_max - hx_min)

                        ry1 = max(0, hy_min - int(head_w * 0.65))
                        ry2 = max(0, hy_min - int(head_w * 0.08))
                        rx1 = max(0, hx_min)
                        rx2 = min(w, hx_max)

                        if ry2 > ry1 and rx2 > rx1:
                            helmet_roi = frame[ry1:ry2, rx1:rx2]
                            if has_safety_helmet(helmet_roi):
                                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)
                                cv2.putText(frame, "HELMET OK", (rx1, max(45, ry1 - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                            else:
                                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2)
                                cv2.putText(frame, "NO HELMET!", (rx1, max(45, ry1 - 6)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                                alerts.append("PPE Alert: No Safety Helmet")

                # B. Sleeping, Sleepy & Ergonomics
                has_shoulders = kp[5][2] > 0.3 and kp[6][2] > 0.3
                has_hips = kp[11][2] > 0.3 and kp[12][2] > 0.3

                if has_shoulders:
                    sh_x, sh_y = (kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2
                    sh_width = math.hypot(kp[5][0] - kp[6][0], kp[5][1] - kp[6][1]) + 1e-6

                    if cfg["mod_bbs"] and kp[0][2] > 0.3:
                        nose_x, nose_y = kp[0][0], kp[0][1]
                        head_drop = sh_y - nose_y
                        if head_drop < (sh_width * 0.08):
                            alerts.append("BBS EMERGENCY: Worker Sleeping!")
                            cv2.putText(frame, "SLEEPING!", (int(nose_x) - 35, max(45, int(nose_y) - 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        elif head_drop < (sh_width * 0.25):
                            alerts.append("BBS: Sleepy / Drowsy")
                            cv2.putText(frame, "SLEEPY / DROWSY", (int(nose_x) - 40, max(45, int(nose_y) - 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                    if cfg["mod_ergo"] and kp[0][2] > 0.3:
                        nose_y = kp[0][1]
                        for wrist_idx in (9, 10):
                            if kp[wrist_idx][2] > 0.35 and kp[wrist_idx][1] < (nose_y - sh_width * 0.35):
                                alerts.append("Ergonomics: Unsafe Overhead Reach")
                                cv2.putText(frame, "OVERHEAD REACH RISK", (int(kp[wrist_idx][0]) - 40, max(45, int(kp[wrist_idx][1]))),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                                break

                    if has_hips:
                        hip_x, hip_y = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
                        angle = math.degrees(math.atan2(abs(sh_x - hip_x), abs(sh_y - hip_y) + 1e-6))

                        line_color = (0, 255, 0)
                        if cfg["mod_bbs"] and angle > 65:
                            line_color = (0, 0, 255)
                            alerts.append("BBS EMERGENCY: Sleeping / Man-Down!")
                            cv2.putText(frame, "SLEEPING / MAN-DOWN!", (int(sh_x), max(45, int(sh_y) - 15)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                        elif cfg["mod_ergo"] and angle > 42:
                            line_color = (0, 165, 255)
                            alerts.append(f"Ergonomics: High Spine Bend ({int(angle)} deg)")
                            cv2.putText(frame, f"BAD POSTURE ({int(angle)} deg)", (int(sh_x), max(45, int(sh_y) - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

                        cv2.line(frame, (int(sh_x), int(sh_y)), (int(hip_x), int(hip_y)), line_color, 3)

                # C. Smoking / Cigarette (Hand-to-Mouth)
                if cfg["mod_bbs"] and kp[0][2] > 0.3:
                    nose_x, nose_y = kp[0][0], kp[0][1]
                    for wrist_idx in (9, 10):
                        if kp[wrist_idx][2] > 0.3:
                            wx, wy = kp[wrist_idx][0], kp[wrist_idx][1]
                            if math.hypot(wx - nose_x, wy - nose_y) < 45:
                                alerts.append("BBS: Possible Smoking / Cigarette")
                                cv2.putText(frame, "CHECK: SMOKING / CIGARETTE", (int(nose_x) - 45, min(h - 10, int(nose_y) + 25)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)
                                break

    # 3. Fire Detection (Tunable HSV Heuristic — works for lighters & fire clips)
    if cfg["mod_fire"]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fire_mask = cv2.inRange(hsv, (0, 120, 200), (35, 255, 255))
        fire_ratio = np.sum(fire_mask > 0) / (h * w)
        if fire_ratio > (cfg["fire_sens"] / 1000.0):
            fire_detected = True
            alerts.insert(0, "CRITICAL: Open Flame / Fire Detected!")
            contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) > 150:
                    fx, fy, fw, fh = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 0, 255), 3)
            cv2.putText(frame, "FIRE DETECTED!", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    # 4. Custom Uploaded Model
    if cfg["custom_model"] is not None:
        c_res = cfg["custom_model"](frame, conf=0.4, verbose=False)[0]
        frame = c_res.plot()
        for box in c_res.boxes:
            cname = cfg["custom_model"].names[int(box.cls[0])]
            if "fire" in cname.lower() or "flame" in cname.lower():
                fire_detected = True
                alerts.insert(0, f"CRITICAL: {cname}")
            elif any(k in cname.lower() for k in ["no", "smoke", "cigarette", "sleep", "phone", "eat"]):
                alerts.append(f"Custom AI Alert: {cname}")

    alerts = list(dict.fromkeys(alerts))

    # Blinking Red Frame Border directly on Video during Fire
    if fire_detected and (int(time.time() * 4) % 2 == 0):
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 16)

    # Top Status Bar
    if fire_detected:
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 230), -1)
        cv2.putText(frame, "FIRE ALARM ACTIVE! " + " | ".join(alerts)[:70], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    elif alerts:
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 120, 220), -1)
        cv2.putText(frame, "ALERT: " + " | ".join(alerts)[:80], (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 150, 0), -1)
        cv2.putText(frame, "STATUS: ALL SAFETY PARAMETERS NORMAL", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return frame, alerts, fire_detected

current_cfg = {
    "mod_helmet": mod_helmet,
    "mod_vest": mod_vest,
    "mod_fire": mod_fire,
    "fire_sens": fire_sens,
    "mod_ergo": mod_ergo,
    "mod_bbs": mod_bbs,
    "mod_crowd": mod_crowd,
    "max_workers": max_workers,
    "custom_model": custom_model,
}

if "alert_logs" not in st.session_state:
    st.session_state.alert_logs = []

# --- MAIN UI LAYOUT ---
col1, col2 = st.columns([2.2, 1])

# --- MODE 1: LIVE BROWSER VIDEO (WEBRTC) ---
if input_mode == "Live Browser Video (Webcam / Mobile)":
    class SafetyVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.cfg = current_cfg
            self.latest_alerts = []
            self.fire_active = False

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img = cv2.resize(img, (640, 360))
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
            media_stream_constraints={"video": {"width": 640, "height": 360}, "audio": False},
            async_processing=True,
        )
        if ctx.video_processor:
            ctx.video_processor.cfg = current_cfg

    # Live Alert Panel rendered DIRECTLY inside col2 so it updates every second beside the video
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
                    st.warning("⚠️ ACTIVE ALERTS:\n\n" + "\n".join(f"• {a}" for a in alerts))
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

# --- MODE 2: BROWSER CAMERA SNAPSHOT (PHOTO) ---
elif input_mode == "Browser Camera Snapshot (Photo)":
    with col1:
        img_file = st.camera_input("Capture Photo from Webcam / Mobile Camera")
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
        annotated, alerts, fire_detected = process_frame(frame, current_cfg)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        if fire_detected:
            alert_banner.error("🔥 " + " | ".join(alerts))
        elif alerts:
            alert_banner.warning("⚠️ " + " | ".join(alerts))
        else:
            alert_banner.success("✅ Safe — No Hazards Detected")

        update_alarm_effects(sound_placeholder, fire_detected, len(alerts) > 0 and not fire_detected, enable_sound)

        if alerts:
            for a in alerts:
                st.session_state.alert_logs.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Violation / Hazard": a})
            st.session_state.alert_logs = st.session_state.alert_logs[:20]
        if st.session_state.alert_logs:
            log_placeholder.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)

# --- HELPER FOR VIDEO FILE / RTSP ---
def run_video_stream(cap, video_placeholder, alert_banner, log_placeholder, sound_placeholder):
    stop_btn = st.button("⏹️ Stop Detection")

    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (800, 450))
        annotated, alerts, fire_detected = process_frame(frame, current_cfg)
        video_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        if fire_detected:
            alert_banner.error("🔥 FIRE ALARM ACTIVE! " + " | ".join(alerts))
        elif alerts:
            alert_banner.warning("⚠️ " + " | ".join(alerts))
        else:
            alert_banner.success("✅ All Monitored Safety Parameters Normal")

        update_alarm_effects(sound_placeholder, fire_detected, len(alerts) > 0 and not fire_detected, enable_sound)

        if alerts:
            for a in alerts:
                st.session_state.alert_logs.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Violation / Hazard": a})
            st.session_state.alert_logs = st.session_state.alert_logs[:20]

        if st.session_state.alert_logs:
            log_placeholder.dataframe(pd.DataFrame(st.session_state.alert_logs), use_container_width=True, hide_index=True)

    update_alarm_effects(sound_placeholder, False, False, False)
    cap.release()

# --- MODE 3: UPLOAD VIDEO CLIP ---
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

# --- MODE 4: LIVE CCTV / RTSP (LOCAL PC) ---
elif input_mode == "Live CCTV / RTSP (Local PC)":
    with col1:
        st.info("Use `0` for your local laptop webcam, or paste a CCTV URL like `rtsp://user:pass@192.168.1.50:554/stream1`.")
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
