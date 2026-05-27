"""
ear_utils.py — Eye Aspect Ratio utilities
Reusable module for EAR calculation and eye landmark processing.
"""

import numpy as np
from scipy.spatial import distance as dist


def eye_aspect_ratio(eye):
    """
    Compute Eye Aspect Ratio (EAR) from 6 eye landmark points.

    Formula:
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)

    Landmark layout:
        p2  p3
    p1          p4
        p6  p5

    Args:
        eye (np.ndarray): Array of shape (6, 2) with (x, y) coordinates.

    Returns:
        float: EAR value.
            ~0.0  → fully closed
            ~0.25 → threshold (blinking / drowsy)
            ~0.30 → open
    """
    A = dist.euclidean(eye[1], eye[5])  # p2 to p6 (vertical)
    B = dist.euclidean(eye[2], eye[4])  # p3 to p5 (vertical)
    C = dist.euclidean(eye[0], eye[3])  # p1 to p4 (horizontal)
    return (A + B) / (2.0 * C)


def average_ear(left_eye, right_eye):
    """Return average EAR across both eyes."""
    return (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0


def is_drowsy(ear, threshold=0.25):
    """Return True if EAR is below the drowsiness threshold."""
    return ear < threshold


def ear_status_label(ear, threshold=0.25):
    """Return a human-readable status string."""
    if ear < threshold:
        return "CLOSED / DROWSY"
    elif ear < threshold + 0.05:
        return "BLINKING"
    else:
        return "OPEN"
