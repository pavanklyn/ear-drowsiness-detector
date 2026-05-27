"""
Eye Aspect Ratio (EAR) Drowsiness Detection System
====================================================
Uses MediaPipe Face Mesh for facial landmarks — no dlib required.

Usage:
    python drowsiness_detector.py

Controls:
    q = quit
    r = reset alarm
"""

import os
import sys

try:
    import cv2
    import numpy as np
    from scipy.spatial import distance as dist
    import mediapipe as mp
except ImportError as e:
    missing = getattr(e, "name", str(e))
    print(f"[ERROR] Missing dependency: {missing}")
    print("Install required packages: opencv-python, numpy, scipy, mediapipe")
    sys.exit(1)

# ── Eye landmark indices (MediaPipe 468-point mesh) ──────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ── Config ───────────────────────────────────────────────────────────────────
EAR_THRESHOLD     = 0.25
EAR_CONSEC_FRAMES = 48
SOUND_PATH        = "sounds/alarm.wav"

# ── Pygame audio ─────────────────────────────────────────────────────────────
alarm_on = False
try:
    import pygame
    pygame.mixer.init()
    PYGAME_OK = True
except:
    PYGAME_OK = False

def trigger_alarm():
    global alarm_on
    if not alarm_on:
        alarm_on = True
        print("[ALARM] Drowsiness detected!")
        if PYGAME_OK and os.path.exists(SOUND_PATH):
            try:
                pygame.mixer.music.load(SOUND_PATH)
                pygame.mixer.music.play(-1)
            except:
                pass

def stop_alarm():
    global alarm_on
    if alarm_on:
        alarm_on = False
        if PYGAME_OK:
            try:
                pygame.mixer.music.stop()
            except:
                pass

# ── EAR ──────────────────────────────────────────────────────────────────────
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def get_eye_coords(landmarks, indices, w, h):
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in indices])

# ── Draw ─────────────────────────────────────────────────────────────────────
def draw_eye(frame, coords, color):
    hull = cv2.convexHull(coords.astype(np.int32))
    cv2.drawContours(frame, [hull], -1, color, 1)

def draw_ui(frame, ear, counter, alarm_active):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (310, 185), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    color  = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
    status = "OPEN" if ear >= EAR_THRESHOLD else "CLOSED"

    cv2.putText(frame, f"EAR : {ear:.3f}",  (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(frame, f"Eyes: {status}",   (10, 62),  cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)
    cv2.putText(frame, f"Closed: {counter}/{EAR_CONSEC_FRAMES}", (10, 92),  cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200,200,200), 1)
    cv2.putText(frame, f"Threshold: {EAR_THRESHOLD}", (10, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150,150,150), 1)
    cv2.putText(frame, "Q=quit  R=reset", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120,120,120), 1)

    # EAR bar
    bar = int(min(ear / 0.4, 1.0) * 290)
    cv2.rectangle(frame, (10, 158), (300, 175), (40,40,40), -1)
    cv2.rectangle(frame, (10, 158), (10+bar, 175), color, -1)

    if alarm_active:
        cv2.rectangle(frame, (0, h-65), (w, h), (0, 0, 180), -1)
        cv2.putText(frame, "DROWSINESS ALERT! WAKE UP!", (20, h-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,0), 2)

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    BaseOptions          = mp.tasks.BaseOptions
    FaceLandmarker       = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions= mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode    = mp.tasks.vision.RunningMode

    # Auto-download model on first run
    model_path = "face_landmarker.task"
    if not os.path.exists(model_path):
        print("[INFO] Downloading MediaPipe face landmark model (~5MB)...")
        import urllib.request
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            model_path
        )
        print("[INFO] Model downloaded!")

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    frame_counter = 0
    print("[INFO] Running. Press Q to quit, R to reset alarm.\n")

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame     = cv2.flip(frame, 1)
            h, w      = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result    = landmarker.detect(mp_image)

            ear = 0.0

            if result.face_landmarks:
                lm        = result.face_landmarks[0]
                left_eye  = get_eye_coords(lm, LEFT_EYE,  w, h)
                right_eye = get_eye_coords(lm, RIGHT_EYE, w, h)
                ear       = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0

                color = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
                draw_eye(frame, left_eye,  color)
                draw_eye(frame, right_eye, color)

                if ear < EAR_THRESHOLD:
                    frame_counter += 1
                    if frame_counter >= EAR_CONSEC_FRAMES:
                        trigger_alarm()
                else:
                    frame_counter = 0
                    stop_alarm()
            else:
                frame_counter = 0
                cv2.putText(frame, "No face detected", (w//2-130, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,165,255), 2)

            draw_ui(frame, ear, frame_counter, alarm_on)
            cv2.imshow("EAR Drowsiness Detector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                stop_alarm()
                frame_counter = 0

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")

if __name__ == "__main__":
    main()