# 🚗 Real-Time Driver Drowsiness & Fatigue Detector

A computer vision system that monitors a driver's face in real time and raises an alert the moment it detects **closed eyes** or **yawning** — two of the earliest visible signs of driver fatigue. Built with MediaPipe Face Mesh, OpenCV, and a live Streamlit dashboard.

## 🧠 How It Works

1. **Face landmark detection** — MediaPipe's pretrained Face Mesh model locates 468 3D landmarks on the driver's face in every frame, including refined landmarks around the eyes and iris.
2. **Eye Aspect Ratio (EAR)** — a geometric ratio computed from six landmark points around each eye. EAR drops sharply when the eyes close.
3. **Mouth Aspect Ratio (MAR)** — the same idea applied to the mouth outline, used to detect wide-open yawns.
4. **Temporal thresholding** — a single low-EAR frame could just be a blink, so the system only raises a drowsiness alert after **N consecutive frames** stay below threshold (default ~20 frames, roughly 1–1.5 seconds). The same logic applies to yawns.
5. **Alert** — once triggered, an audible beep (generated in-memory with NumPy, no external sound file needed) plays via `pygame.mixer`, and the UI shows a red/orange status banner.

No deep learning model is trained here — the intelligence comes from MediaPipe's pretrained landmark detector plus classic geometric feature engineering (EAR/MAR), which is why it runs smoothly in real time on a normal laptop CPU.

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Face landmark detection | MediaPipe Face Mesh (pretrained) |
| Video capture & image processing | OpenCV |
| Numerical computation | NumPy |
| Audio alerts | Pygame (in-memory generated tones) |
| Web dashboard | Streamlit |

---

## 📂 Project Structure

```
opencv-drowsiness-detector/
├── drowsiness_detector.py   # Standalone OpenCV window version (no UI framework)
├── app.py                   # Streamlit dashboard version (recommended for demos)
├── requirements.txt
└── README.md
```

There are two ways to run this project:
- **`drowsiness_detector.py`** — a plain OpenCV window, good for quick local testing.
- **`app.py`** — a full Streamlit dashboard with live threshold tuning and stats, better for a portfolio demo or video recording.

---

## ⚙️ Setup

**1. Clone the repo**
```bash
git clone https://github.com/<your-username>/opencv-drowsiness-detector.git
cd opencv-drowsiness-detector
```

**2. Create a virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

**Streamlit dashboard (recommended):**
```bash
streamlit run app.py
```
Then click **Start Camera** in the sidebar. Adjust the EAR/MAR thresholds live using the sliders — tune them to your own face and lighting for best accuracy.

> ⚠️ **Note on camera access:** this app accesses the webcam on whatever machine runs the script (`cv2.VideoCapture`). If deployed to a cloud host (e.g. Streamlit Community Cloud), it will **not** be able to access a visitor's browser camera — cloud servers have no physical webcam. The live demo link below is for viewing the UI/code; camera features require running the app locally on your own machine.

**Plain OpenCV window:**
```bash
python drowsiness_detector.py
```
Press `q` to quit.

---

## 🎛️ Tuning the Thresholds

EAR and MAR values vary slightly from person to person and depend on lighting and camera angle. If the app isn't triggering correctly:

1. Run it and watch the live `EAR` value on screen with your eyes open normally — note the typical value.
2. Close your eyes and watch how low it drops.
3. Set `EAR_THRESHOLD` roughly halfway between those two values.
4. Do the same for `MAR_THRESHOLD` using a normal mouth vs. a yawn.

The Streamlit version lets you do this live with sliders — no code editing or restarting required.

---

## 🚀 Possible Improvements

- Head-pose estimation to detect looking away from the road, not just eye closure
- Blink-rate tracking over time as an additional fatigue signal
- Logging drowsy/yawn events with timestamps to a CSV for trip-level analysis
- Deploying as a lightweight desktop app (PyInstaller) for in-vehicle use
- Swapping the geometric EAR/MAR approach for a trained CNN classifier as a comparison baseline

---

## 📖 Background

This project was built as a hands-on computer vision portfolio piece, applying pretrained facial landmark detection to a practical real-world safety problem. It's part of a broader set of CV/ML projects exploring both classical geometric feature engineering (this project) and deep learning approaches (e.g. deepfake detection with CNN/BiLSTM).
