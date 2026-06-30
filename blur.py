"""
Peace Gesture Auto-Blur — compatible mediapipe 0.10.30+
Tidak pakai mp.solutions, pakai mp.tasks (API baru).

Cara pakai:
  1. pip install mediapipe opencv-python
  2. python blur.py
     → Model hand_landmarker.task akan didownload otomatis (~8 MB)

Behavior:
  - Tampilan bersih: hanya video kamera, tanpa skeleton/teks/overlay.
  - Saat tangan membentuk gesture Peace (✌), seluruh frame akan di-blur.
  - Blur aktif real-time, selama tangan masih peace. Begitu tangan berubah
    posisi (bukan peace lagi), blur langsung hilang.
  - Tekan 'Q' untuk keluar.
"""

import os
import math
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

# ─── Download model kalau belum ada ──────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print(f"[INFO] Downloading model ke '{MODEL_PATH}' ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("[INFO] Download selesai.")

# ─── Setup HandLandmarker ─────────────────────────────────────────────────────

options = mp_vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

detector = mp_vision.HandLandmarker.create_from_options(options)

# ─── Helper Functions ─────────────────────────────────────────────────────────

def dist(a, b):
    """Jarak Euclidean 2D antara dua landmark (pakai x,y saja)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_extended(landmarks, tip_idx, pip_idx, mcp_idx, wrist_idx=0):
    """
    Jari dianggap EXTENDED (lurus/terbuka) kalau jarak ujung jari (tip) ke
    pergelangan tangan (wrist) jelas lebih jauh dibanding jarak pangkal jari
    (mcp) ke pergelangan tangan. Pendekatan berbasis jarak ini lebih tahan
    terhadap rotasi/kemiringan tangan dibanding cuma bandingin koordinat y.
    """
    wrist = landmarks[wrist_idx]
    tip   = landmarks[tip_idx]
    mcp   = landmarks[mcp_idx]

    tip_to_wrist = dist(tip, wrist)
    mcp_to_wrist = dist(mcp, wrist)

    ratio = tip_to_wrist / mcp_to_wrist if mcp_to_wrist > 0 else 0
    return ratio > 1.3


def is_peace(landmarks):
    """
    Peace ✌️:
      - Telunjuk (index)  : EXTENDED (tip=8,  pip=6,  mcp=5)
      - Tengah (middle)   : EXTENDED (tip=12, pip=10, mcp=9)
      - Manis (ring)      : FOLDED   (tip=16, pip=14, mcp=13)
      - Kelingking (pinky): FOLDED   (tip=20, pip=18, mcp=17)
    """
    index_ext  = finger_extended(landmarks, 8,  6,  5)
    middle_ext = finger_extended(landmarks, 12, 10, 9)
    ring_ext   = finger_extended(landmarks, 16, 14, 13)
    pinky_ext  = finger_extended(landmarks, 20, 18, 17)

    return index_ext and middle_ext and not ring_ext and not pinky_ext


# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka.")
        return

    timestamp_ms = 0  # wajib naik terus untuk VIDEO mode

    while True:
        success, frame = cap.read()
        if not success:
            continue

        # Flip horizontal (efek cermin)
        frame = cv2.flip(frame, 1)

        # Konversi ke RGB untuk MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Deteksi (VIDEO mode butuh timestamp naik terus)
        timestamp_ms += 33  # ~30fps
        result = detector.detect_for_video(mp_image, timestamp_ms)

        peace_detected = False
        if result.hand_landmarks:
            for hand_lms in result.hand_landmarks:
                if is_peace(hand_lms):
                    peace_detected = True
                    break

        # ─── Blur seluruh frame kalau peace terdeteksi ─────────────────────────
        if peace_detected:
            frame = cv2.GaussianBlur(frame, (55, 55), 0)

        cv2.imshow("Peace Gesture Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("[INFO] Selesai.")


if __name__ == "__main__":
    main()