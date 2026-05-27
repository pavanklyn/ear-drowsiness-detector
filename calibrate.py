"""
calibrate.py — EAR Threshold Calibration Tool
==============================================
Run this before the main detector to find your personal EAR threshold.

Usage:
    python calibrate.py

Instructions:
    1. Keep eyes OPEN for 5 seconds → baseline open EAR recorded
    2. Keep eyes CLOSED for 3 seconds → baseline closed EAR recorded
    3. Recommended threshold is printed and saved to config.json
"""

import cv2
import dlib
import numpy as np
import time
import json
import os
from imutils.video import VideoStream
from imutils import face_utils
import imutils
from ear_utils import eye_aspect_ratio, average_ear

PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
(L_START, L_END) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(R_START, R_END) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]


def collect_ear_samples(vs, detector, predictor, duration, label, color):
    samples = []
    start = time.time()

    while time.time() - start < duration:
        frame = vs.read()
        frame = imutils.resize(frame, width=700)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)

        remaining = int(duration - (time.time() - start)) + 1

        for rect in rects:
            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            left  = shape[L_START:L_END]
            right = shape[R_START:R_END]
            ear   = average_ear(left, right)
            samples.append(ear)

            for eye in [left, right]:
                hull = cv2.convexHull(eye)
                cv2.drawContours(frame, [hull], -1, color, 1)

            cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        overlay_text = f"{label}  ({remaining}s remaining)"
        cv2.putText(frame, overlay_text, (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(frame, (0, frame.shape[0] - 50), (frame.shape[1], frame.shape[0]), (40, 40, 40), -1)
        cv2.putText(frame, overlay_text, (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.imshow("Calibration", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    return samples


def main():
    if not os.path.exists(PREDICTOR_PATH):
        print(f"[ERROR] Predictor not found: {PREDICTOR_PATH}")
        return

    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(PREDICTOR_PATH)

    vs = VideoStream(src=0).start()
    time.sleep(1.0)

    print("\n=== EAR CALIBRATION ===")
    print("Step 1: Keep your eyes OPEN for 5 seconds...")
    input("Press Enter when ready...")
    open_samples = collect_ear_samples(vs, detector, predictor, 5, "EYES OPEN — stay still", (0, 255, 0))

    print("\nStep 2: Keep your eyes CLOSED for 3 seconds...")
    input("Press Enter when ready...")
    closed_samples = collect_ear_samples(vs, detector, predictor, 3, "EYES CLOSED", (0, 0, 255))

    vs.stop()
    cv2.destroyAllWindows()

    if not open_samples or not closed_samples:
        print("[ERROR] Could not collect samples. Check camera and lighting.")
        return

    mean_open   = np.mean(open_samples)
    mean_closed = np.mean(closed_samples)
    threshold   = (mean_open + mean_closed) / 2.0

    print(f"\n=== RESULTS ===")
    print(f"  Mean EAR (eyes open):   {mean_open:.4f}")
    print(f"  Mean EAR (eyes closed): {mean_closed:.4f}")
    print(f"  Recommended threshold:  {threshold:.4f}")

    config = {
        "ear_threshold": round(threshold, 3),
        "mean_open": round(mean_open, 4),
        "mean_closed": round(mean_closed, 4),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open("config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\n  Config saved to config.json")
    print(f"\n  Run detector with:")
    print(f"    python drowsiness_detector.py -t {threshold:.3f}\n")


if __name__ == "__main__":
    main()
