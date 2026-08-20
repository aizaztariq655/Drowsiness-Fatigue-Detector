"""
Real-Time Driver Drowsiness & Distraction Detector
----------------------------------------------------
Uses MediaPipe Face Mesh (pretrained) to find facial landmarks,
then computes Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR)
to detect closed eyes (drowsiness) and yawning (fatigue).

Run:  python drowsiness_detector.py
Quit: press 'q' while the webcam window is focused
"""

import cv2
import time
import numpy as np
import mediapipe as mp
import pygame

# ----------------------------
# 1. CONFIG / THRESHOLDS
#    (you WILL tune these in Step 5 of the README using your own face)
# ----------------------------
EAR_THRESHOLD = 0.21          # below this = eyes considered "closed"
EAR_CONSEC_FRAMES = 20         # how many consecutive closed-eye frames = drowsy alert (~1-1.5 sec at 15-20fps)
MAR_THRESHOLD = 0.6            # above this = mouth considered "open wide" (yawn)
MAR_CONSEC_FRAMES = 15         # consecutive frames of open mouth to confirm yawn


# ----------------------------
# 2. MEDIAPIPE SETUP
# ----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,   # gives extra iris landmarks, more accurate eye tracking
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Landmark indices for MediaPipe's 468-point face mesh
# (these specific points trace the eye and mouth outlines)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 39, 181, 0, 17, 269, 405]  # outer mouth outline points

# ----------------------------
# 3. SOUND ALERT SETUP
# ----------------------------
pygame.mixer.init(frequency=44100, size=-16, channels=2)

def generate_beep(frequency=1000, duration_ms=400, volume=0.5):
    """Creates a beep sound in memory — no .wav file needed."""
    sample_rate = 44100
    n_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n_samples, False)
    wave = np.sin(frequency * t * 2 * np.pi)
    audio = (wave * volume * 32767).astype(np.int16)
    stereo_audio = np.column_stack((audio, audio))
    return pygame.sndarray.make_sound(stereo_audio)

alert_sound = generate_beep(frequency=1000, duration_ms=400)


def play_alert():
    if alert_sound and not pygame.mixer.get_busy():
        alert_sound.play()

# ----------------------------
# 4. EAR / MAR MATH
# ----------------------------
def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    # vertical distances
    v1 = euclidean(pts[1], pts[5])
    v2 = euclidean(pts[2], pts[4])
    # horizontal distance
    horiz = euclidean(pts[0], pts[3])
    ear = (v1 + v2) / (2.0 * horiz)
    return ear


def mouth_aspect_ratio(landmarks, mouth_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
    vertical = euclidean(pts[2], pts[3]) + euclidean(pts[4], pts[5]) + euclidean(pts[6], pts[7])
    horizontal = euclidean(pts[0], pts[1])
    mar = vertical / (3.0 * horizontal)
    return mar


# ----------------------------
# 5. MAIN LOOP
# ----------------------------
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Check camera index / permissions.")
        return

    eye_closed_counter = 0
    yawn_counter = 0
    drowsy_alert_active = False
    yawn_alert_active = False

    prev_time = time.time()

    print("Starting drowsiness detector. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror view, feels more natural
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        status_text = "Normal"
        status_color = (0, 255, 0)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(landmarks, MOUTH, w, h)

            # --- Drowsiness logic (eyes closed too long) ---
            if avg_ear < EAR_THRESHOLD:
                eye_closed_counter += 1
            else:
                eye_closed_counter = 0
                drowsy_alert_active = False

            if eye_closed_counter >= EAR_CONSEC_FRAMES:
                drowsy_alert_active = True
                status_text = "DROWSINESS DETECTED!"
                status_color = (0, 0, 255)
                play_alert()

            # --- Yawn logic ---
            if mar > MAR_THRESHOLD:
                yawn_counter += 1
            else:
                yawn_counter = 0
                yawn_alert_active = False

            if yawn_counter >= MAR_CONSEC_FRAMES:
                yawn_alert_active = True
                status_text = "YAWNING - FATIGUE WARNING!"
                status_color = (0, 165, 255)
                play_alert()

            # --- Draw landmarks for eyes/mouth (visual feedback) ---
            for idx in LEFT_EYE + RIGHT_EYE + MOUTH:
                pt = landmarks[idx]
                cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 2, (255, 255, 0), -1)

            # --- Debug values on screen (this is what you'll watch in Step 5) ---
            cv2.putText(frame, f"EAR: {avg_ear:.3f}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar:.3f}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            status_text = "No face detected"
            status_color = (0, 255, 255)

        # --- FPS counter ---
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # --- Status banner ---
        cv2.rectangle(frame, (0, 0), (w, 45), status_color, -1)
        cv2.putText(frame, status_text, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Driver Drowsiness Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()