"""
Driver Drowsiness Detector — Streamlit UI
-------------------------------------------
Wraps the core MediaPipe EAR/MAR detection logic in a presentable
web dashboard: live webcam feed, adjustable thresholds, real-time
stats, and an audio alert — all running locally.

Run:  streamlit run app.py
Quit: click "Stop Camera" in the sidebar, or close the browser tab
"""

import time
import numpy as np
import cv2
import mediapipe as mp
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Driver Drowsiness Detector",
    page_icon="🚗",
    layout="wide",
)

# ============================================================
# STYLING
# ============================================================
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #9CA3AF;
        font-size: 1rem;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .status-box {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
    }
    .status-normal { background-color: #064E3B; color: #34D399; }
    .status-drowsy { background-color: #7F1D1D; color: #FCA5A5; }
    .status-yawn   { background-color: #78350F; color: #FCD34D; }
    .status-none   { background-color: #1F2937; color: #9CA3AF; }
    .metric-card {
        background-color: #111827;
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 0.8rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🚗 Driver Drowsiness Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Real-time eye-closure & yawn detection using MediaPipe Face Mesh + OpenCV</p>', unsafe_allow_html=True)

# ============================================================
# SIDEBAR — CONTROLS
# ============================================================
st.sidebar.header("⚙️ Settings")

EAR_THRESHOLD = st.sidebar.slider("EAR Threshold (eyes closed below this)", 0.10, 0.35, 0.21, 0.01)
EAR_CONSEC_FRAMES = st.sidebar.slider("Consecutive frames for drowsy alert", 5, 40, 20, 1)
MAR_THRESHOLD = st.sidebar.slider("MAR Threshold (mouth open above this)", 0.3, 1.0, 0.6, 0.05)
MAR_CONSEC_FRAMES = st.sidebar.slider("Consecutive frames for yawn alert", 5, 40, 15, 1)
CAM_INDEX = st.sidebar.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)
enable_sound = st.sidebar.checkbox("🔊 Enable sound alert", value=True)

st.sidebar.markdown("---")
start_btn = st.sidebar.button("▶️ Start Camera", use_container_width=True)
stop_btn = st.sidebar.button("⏹️ Stop Camera", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Tune thresholds live while the camera runs — watch the EAR/MAR values below and adjust to fit your own face and lighting.")

# ============================================================
# SESSION STATE
# ============================================================
if "running" not in st.session_state:
    st.session_state.running = False

if start_btn:
    st.session_state.running = True
if stop_btn:
    st.session_state.running = False

# ============================================================
# MEDIAPIPE SETUP
# ============================================================
@st.cache_resource
def load_face_mesh():
    mp_face_mesh = mp.solutions.face_mesh
    return mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

face_mesh = load_face_mesh()

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 39, 181, 0, 17, 269, 405]

# ----------------------------
# 3. SOUND ALERT SETUP
# ----------------------------
@st.cache_resource
def get_beep_sounds():
    """Try to initialize pygame beeps. If it fails (e.g. on Streamlit Cloud),
    return dummy functions that do nothing."""
    try:
        import pygame
        pygame.mixer.init(frequency=44100, size=-16, channels=2)

        def generate_beep(frequency=1000, duration_ms=400, volume=0.5):
            sample_rate = 44100
            n_samples = int(sample_rate * duration_ms / 1000)
            t = np.linspace(0, duration_ms / 1000, n_samples, False)
            wave = np.sin(frequency * t * 2 * np.pi)
            audio = (wave * volume * 32767).astype(np.int16)
            stereo_audio = np.column_stack((audio, audio))
            return pygame.sndarray.make_sound(stereo_audio)

        drowsy_beep = generate_beep(frequency=1200, duration_ms=400)
        yawn_beep = generate_beep(frequency=700, duration_ms=400)
        return drowsy_beep, yawn_beep
    except Exception:
        # Pygame not available (e.g. Streamlit Cloud) — return dummy sounds
        return None, None


drowsy_beep, yawn_beep = get_beep_sounds()


def play_beep(sound):
    """Play a beep sound if available (None on cloud)."""
    if sound is None or not enable_sound:
        return
    try:
        import pygame
        if not pygame.mixer.get_busy():
            sound.play()
    except Exception:
        pass

# ============================================================
# EAR / MAR MATH
# ============================================================
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    horiz = euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * horiz)


def mouth_aspect_ratio(landmarks, mouth_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
    vertical = euclidean(pts[2], pts[3]) + euclidean(pts[4], pts[5]) + euclidean(pts[6], pts[7])
    horizontal = euclidean(pts[0], pts[1])
    return vertical / (3.0 * horizontal)


# ============================================================
# LAYOUT
# ============================================================
col1, col2 = st.columns([2.2, 1])

with col1:
    frame_placeholder = st.empty()
    status_placeholder = st.empty()

with col2:
    st.markdown("### 📊 Live Metrics")
    ear_placeholder = st.empty()
    mar_placeholder = st.empty()
    fps_placeholder = st.empty()
    st.markdown("---")
    st.markdown("### 📈 Session Stats")
    drowsy_count_placeholder = st.empty()
    yawn_count_placeholder = st.empty()

if not st.session_state.running:
    frame_placeholder.info("👈 Click **Start Camera** in the sidebar to begin monitoring.")
    status_placeholder.markdown('<div class="status-box status-none">Camera Off</div>', unsafe_allow_html=True)

# ============================================================
# MAIN LOOP
# ============================================================
if st.session_state.running:
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

    if not cap.isOpened():
        st.error("❌ Could not open webcam. Check the camera index or close other apps using the camera.")
        st.session_state.running = False
    else:
        eye_closed_counter = 0
        yawn_counter = 0
        drowsy_events = 0
        yawn_events = 0
        prev_drowsy_state = False
        prev_yawn_state = False
        prev_time = time.time()

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("Lost camera feed.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            status_text = "Normal"
            status_class = "status-normal"
            avg_ear, mar = 0.0, 0.0

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                avg_ear = (left_ear + right_ear) / 2.0
                mar = mouth_aspect_ratio(landmarks, MOUTH, w, h)

                # Drowsiness logic
                if avg_ear < EAR_THRESHOLD:
                    eye_closed_counter += 1
                else:
                    eye_closed_counter = 0
                    prev_drowsy_state = False

                if eye_closed_counter >= EAR_CONSEC_FRAMES:
                    status_text = "DROWSINESS DETECTED!"
                    status_class = "status-drowsy"
                    play_beep(drowsy_beep)
                    if not prev_drowsy_state:
                        drowsy_events += 1
                        prev_drowsy_state = True

                # Yawn logic
                if mar > MAR_THRESHOLD:
                    yawn_counter += 1
                else:
                    yawn_counter = 0
                    prev_yawn_state = False

                if yawn_counter >= MAR_CONSEC_FRAMES:
                    status_text = "YAWNING - FATIGUE WARNING!"
                    status_class = "status-yawn"
                    play_beep(yawn_beep)
                    if not prev_yawn_state:
                        yawn_events += 1
                        prev_yawn_state = True

                # Draw landmarks
                for idx in LEFT_EYE + RIGHT_EYE + MOUTH:
                    pt = landmarks[idx]
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 2, (255, 255, 0), -1)
            else:
                status_text = "No face detected"
                status_class = "status-none"

            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
            prev_time = curr_time

            frame_rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb_display, channels="RGB", use_container_width=True)
            status_placeholder.markdown(f'<div class="status-box {status_class}">{status_text}</div>', unsafe_allow_html=True)

            ear_placeholder.markdown(f'<div class="metric-card"><b>EAR</b><br>{avg_ear:.3f}</div>', unsafe_allow_html=True)
            mar_placeholder.markdown(f'<div class="metric-card"><b>MAR</b><br>{mar:.3f}</div>', unsafe_allow_html=True)
            fps_placeholder.markdown(f'<div class="metric-card"><b>FPS</b><br>{int(fps)}</div>', unsafe_allow_html=True)
            drowsy_count_placeholder.markdown(f'<div class="metric-card">😴 Drowsy alerts: <b>{drowsy_events}</b></div>', unsafe_allow_html=True)
            yawn_count_placeholder.markdown(f'<div class="metric-card">🥱 Yawn alerts: <b>{yawn_events}</b></div>', unsafe_allow_html=True)

        cap.release()
