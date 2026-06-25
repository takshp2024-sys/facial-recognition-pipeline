"""
Inference pipeline: given an image or webcam stream, detects faces and predicts:
  1. Identity  — who this person is (from trained SVM classifier)
  2. Emotion   — what emotion they are displaying

Usage:
    # Analyze a single image
    python inference.py --image path/to/photo.jpg --classifier output/classifier.pkl

    # Live webcam (press Q to quit)
    python inference.py --webcam --classifier output/classifier.pkl

    # Image with output saved
    python inference.py --image photo.jpg --classifier output/classifier.pkl --save output/result.jpg
"""

import argparse
import logging
import os
import pickle
import sys
import time

import cv2
import numpy as np

# Silence TF/DeepFace startup noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(description="Face recognition + emotion inference")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to input image")
    source.add_argument("--webcam", action="store_true",
                        help="Use live webcam feed")

    parser.add_argument("--classifier", required=True,
                        help="Path to classifier.pkl")
    parser.add_argument("--save", default=None,
                        help="Save annotated image/frame to this path")
    parser.add_argument("--confidence-threshold", type=float, default=0.4,
                        help="Minimum SVM probability to display identity")
    parser.add_argument("--no-emotion", action="store_true",
                        help="Skip emotion detection (faster)")
    return parser.parse_args()


def load_classifier(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload["classifier"], payload["normalizer"], payload["label_map"]


def detect_faces(gray_frame):
    """Detect face bounding boxes using OpenCV Haar cascade."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(
        gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    return faces if len(faces) > 0 else []


def get_embedding(face_crop):
    """Generate a 128-D FaceNet embedding for a face crop."""
    from deepface import DeepFace
    try:
        result = DeepFace.represent(
            img_path=face_crop,
            model_name="Facenet",
            enforce_detection=False,
            detector_backend="skip"     # bbox already cropped
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.debug(f"Embedding failed: {e}")
    return None


def predict_identity(embedding, clf, normalizer, label_map, threshold):
    """Return (identity_name, confidence) or ('Unknown', 0) if below threshold."""
    emb_norm = normalizer.transform([embedding])
    probs = clf.predict_proba(emb_norm)[0]
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])

    if best_prob < threshold:
        return "Unknown", best_prob
    return label_map.get(best_idx, str(best_idx)), best_prob


# ──────────────────────────────────────────────
# Frame annotation
# ──────────────────────────────────────────────

def annotate_frame(frame, faces, clf, normalizer, label_map,
                   threshold, run_emotion):
    """Detect identity + emotion for each face and draw annotations."""
    from facial_recognition.emotion import detect_emotion, draw_emotion_overlay

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for (x, y, w, h) in faces:
        # Expand bounding box slightly for embedding quality
        pad = int(0.1 * min(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)
        face_crop = frame[y1:y2, x1:x2]

        # ── Identity ──
        identity = "Unknown"
        confidence = 0.0
        emb = get_embedding(face_crop)
        if emb is not None:
            identity, confidence = predict_identity(
                emb, clf, normalizer, label_map, threshold
            )

        # Choose bounding box colour
        id_color = (0, 220, 0) if identity != "Unknown" else (60, 60, 200)
        cv2.rectangle(frame, (x, y), (x + w, y + h), id_color, 2)

        # Identity label
        id_label = f"{identity} ({confidence*100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(id_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x, y + h), (x + tw + 8, y + h + th + 8),
                      id_color, -1)
        cv2.putText(frame, id_label, (x + 4, y + h + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)

        # ── Emotion ──
        if run_emotion:
            emotion_result = detect_emotion(face_crop)
            if emotion_result:
                frame = draw_emotion_overlay(frame, emotion_result, x, y, w, h)

    return frame


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def run_on_image(args, clf, normalizer, label_map):
    frame = cv2.imread(args.image)
    if frame is None:
        logger.error(f"Cannot read image: {args.image}")
        sys.exit(1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    logger.info(f"Detected {len(faces)} face(s)")

    annotated = annotate_frame(
        frame, faces, clf, normalizer, label_map,
        args.confidence_threshold, not args.no_emotion
    )

    if args.save:
        cv2.imwrite(args.save, annotated)
        logger.info(f"Saved annotated image → {args.save}")

    cv2.imshow("Facial Recognition + Emotion", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(args, clf, normalizer, label_map):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Cannot open webcam.")
        sys.exit(1)

    logger.info("Webcam started. Press Q to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        annotated = annotate_frame(
            frame, faces, clf, normalizer, label_map,
            args.confidence_threshold, not args.no_emotion
        )

        # FPS counter
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1,
                    cv2.LINE_AA)

        cv2.imshow("Facial Recognition + Emotion  [Q to quit]", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if args.save:
        cv2.imwrite(args.save, annotated)
        logger.info(f"Last frame saved → {args.save}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    args = get_args()

    if not os.path.exists(args.classifier):
        logger.error(f"Classifier not found: {args.classifier}")
        sys.exit(1)

    logger.info("Loading classifier...")
    clf, normalizer, label_map = load_classifier(args.classifier)
    logger.info(f"Loaded. {len(label_map)} identities known.")

    if args.webcam:
        run_webcam(args, clf, normalizer, label_map)
    else:
        run_on_image(args, clf, normalizer, label_map)


if __name__ == "__main__":
    main()