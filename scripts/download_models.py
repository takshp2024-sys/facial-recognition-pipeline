"""
Download pre-trained model weights needed by the pipeline:
  1. Dlib 68-point shape predictor
  2. FaceNet weights (handled automatically by DeepFace on first use)

Run once before training or inference:
    python scripts/download_models.py
"""

import bz2
import os
import sys
import urllib.request


DLIB_PREDICTOR_URL = (
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
)
DLIB_PREDICTOR_PATH = os.path.join(
    "facial_recognition", "shape_predictor_68_face_landmarks.dat"
)


def download_with_progress(url, dest_path):
    print(f"Downloading {os.path.basename(dest_path)}...")

    def progress(count, block_size, total_size):
        if total_size > 0:
            pct = count * block_size * 100 / total_size
            filled = int(pct / 2)
            bar = "█" * filled + "░" * (50 - filled)
            sys.stdout.write(f"\r  [{bar}] {min(pct, 100):.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest_path, reporthook=progress)
    print()


def download_dlib_predictor():
    if os.path.exists(DLIB_PREDICTOR_PATH):
        print(f"✓ Shape predictor already exists: {DLIB_PREDICTOR_PATH}")
        return

    bz2_path = DLIB_PREDICTOR_PATH + ".bz2"
    try:
        download_with_progress(DLIB_PREDICTOR_URL, bz2_path)
        print("Decompressing...")
        with bz2.open(bz2_path, "rb") as f_in:
            data = f_in.read()
        with open(DLIB_PREDICTOR_PATH, "wb") as f_out:
            f_out.write(data)
        os.remove(bz2_path)
        print(f"✓ Saved → {DLIB_PREDICTOR_PATH}")
    except Exception as e:
        print(f"✗ Failed to download shape predictor: {e}")
        print("  Download manually from http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")


def warm_up_deepface():
    """Trigger DeepFace to download FaceNet weights on first use."""
    print("Warming up DeepFace / FaceNet (downloads weights on first run)...")
    try:
        import numpy as np
        from deepface import DeepFace

        # Tiny blank image — just enough to trigger weight download
        blank = np.zeros((160, 160, 3), dtype=np.uint8)
        DeepFace.represent(
            img_path=blank,
            model_name="Facenet",
            enforce_detection=False,
            detector_backend="skip"
        )
        print("✓ FaceNet weights ready")
    except Exception as e:
        print(f"Note: DeepFace warm-up skipped ({e})")
        print("  Weights will download automatically on first inference.")


if __name__ == "__main__":
    os.makedirs("facial_recognition", exist_ok=True)
    download_dlib_predictor()
    warm_up_deepface()
    print("\nAll models ready. You're good to go.")