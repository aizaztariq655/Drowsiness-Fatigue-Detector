"""
Webcam diagnostic script.
Run this BEFORE the main detector to confirm the camera itself works.
"""
import cv2

for index in [0, 1, 2]:
    print(f"\n--- Trying camera index {index} (default backend) ---")
    cap = cv2.VideoCapture(index)
    print("isOpened():", cap.isOpened())
    if cap.isOpened():
        ret, frame = cap.read()
        print("read() success:", ret)
        if ret:
            print("Frame shape:", frame.shape)
    cap.release()

    print(f"--- Trying camera index {index} (CAP_DSHOW backend) ---")
    cap2 = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    print("isOpened():", cap2.isOpened())
    if cap2.isOpened():
        ret2, frame2 = cap2.read()
        print("read() success:", ret2)
        if ret2:
            print("Frame shape:", frame2.shape)
    cap2.release()

print("\nDone. Tell Claude which index/backend combo showed 'read() success: True'.")