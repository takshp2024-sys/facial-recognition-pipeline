"""
Emotion detection from facial images using DeepFace.

Detects 7 emotions: angry, disgust, fear, happy, sad, surprise, neutral
Based on facial geometry: eyebrow position, eye shape, lip curvature.

Can be used standalone or imported as a module by the inference pipeline.
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Emoji mapping for display
EMOTION_EMOJI = {
    "angry":    "😠",
    "disgust":  "🤢",
    "fear":     "😨",
    "happy":    "😊",
    "sad":      "😢",
    "surprise": "😲",
    "neutral":  "😐",
}

# BGR colour for each emotion (used for bounding box / overlay)
EMOTION_COLOR = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   180, 0),
    "fear":     (180, 0,   180),
    "happy":    (0,   220, 220),
    "sad":      (220, 100, 0),
    "surprise": (0,   165, 255),
    "neutral":  (180, 180, 180),
}


def detect_emotion(img: np.ndarray) -> Optional[dict]:
    """
    Detect emotion from a face image (BGR or RGB, any size).

    Args:
        img: numpy array face crop (BGR preferred, as returned by cv2.imread)

    Returns:
        dict with keys:
            dominant  : str   — e.g. "happy"
            emoji     : str   — e.g. "😊"
            scores    : dict  — {emotion: confidence_pct}
            color     : tuple — BGR colour for overlay
        or None if detection fails.
    """
    from deepface import DeepFace

    try:
        # DeepFace expects BGR numpy array or file path
        result = DeepFace.analyze(
            img_path=img,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotions = result.get("emotion", {})
        dominant = result.get("dominant_emotion", "neutral")

        return {
            "dominant": dominant,
            "emoji":    EMOTION_EMOJI.get(dominant, ""),
            "scores":   {k: round(v, 1) for k, v in emotions.items()},
            "color":    EMOTION_COLOR.get(dominant, (180, 180, 180)),
        }

    except Exception as e:
        logger.debug(f"Emotion detection failed: {e}")
        return None


def draw_emotion_overlay(frame: np.ndarray, emotion_result: dict,
                          x: int, y: int, w: int, h: int) -> np.ndarray:
    """
    Draw emotion label and confidence bar on the frame.

    Args:
        frame: Full video frame (modified in-place).
        emotion_result: Output from detect_emotion().
        x, y, w, h: Bounding box of the face.

    Returns:
        Modified frame.
    """
    if not emotion_result:
        return frame

    dominant = emotion_result["dominant"]
    emoji = emotion_result["emoji"]
    confidence = emotion_result["scores"].get(dominant, 0)
    color = emotion_result["color"]

    label = f"{emoji} {dominant.capitalize()} ({confidence:.0f}%)"

    # Background pill behind label
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    lx, ly = x, max(y - 10, th + 4)
    cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 8, ly + 2),
                  color, -1)
    cv2.putText(frame, label, (lx + 4, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)

    # Small confidence bar below bounding box
    bar_w = int(w * (confidence / 100))
    cv2.rectangle(frame, (x, y + h + 2), (x + w, y + h + 8),
                  (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y + h + 2), (x + bar_w, y + h + 8),
                  color, -1)

    return frame


def analyze_image_file(img_path: str) -> None:
    """Quick CLI utility: analyze a single image and print results."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read image: {img_path}")
        return

    result = detect_emotion(img)
    if result:
        print(f"\nEmotion: {result['emoji']} {result['dominant'].upper()}")
        print("Scores:")
        for emotion, score in sorted(result["scores"].items(),
                                     key=lambda x: -x[1]):
            bar = "█" * int(score / 5)
            print(f"  {emotion:<10} {bar:<20} {score:.1f}%")
    else:
        print("No face or emotion detected.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python emotion.py <image_path>")
        sys.exit(1)
    analyze_image_file(sys.argv[1])