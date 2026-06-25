"""
Preprocessing pipeline: detect, align, and crop faces from input images.
Uses Dlib for face detection and 68-point landmark-based alignment.
Supports parallel processing across all available CPU cores.

Usage:
    python preprocess.py --input-dir data/ --output-dir output/intermediate --crop-dim 180
"""

import argparse
import logging
import os
import sys
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Preprocess face images")
    parser.add_argument("--input-dir", required=True,
                        help="Directory of identity-labeled images")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to write cropped/aligned images")
    parser.add_argument("--crop-dim", type=int, default=180,
                        help="Output image size (square)")
    parser.add_argument("--predictor-path",
                        default="facial_recognition/shape_predictor_68_face_landmarks.dat",
                        help="Path to Dlib shape predictor .dat file")
    parser.add_argument("--num-processes", type=int, default=None,
                        help="Number of parallel workers (default: all CPUs)")
    return parser.parse_args()


def collect_image_paths(input_dir):
    """Collect all image paths grouped by identity folder."""
    tasks = []
    supported = (".jpg", ".jpeg", ".png", ".bmp")
    for identity in sorted(os.listdir(input_dir)):
        identity_dir = os.path.join(input_dir, identity)
        if not os.path.isdir(identity_dir):
            continue
        for fname in sorted(os.listdir(identity_dir)):
            if fname.lower().endswith(supported):
                tasks.append((identity, os.path.join(identity_dir, fname)))
    return tasks


def process_image(args):
    """
    Detect, align, and save a single face image.
    Called in parallel worker processes.
    """
    identity, input_path, output_dir, crop_dim, predictor_path = args

    # Import here so each worker process loads its own instance
    try:
        from facial_recognition.align_dlib import AlignDlib, INNER_EYES_AND_BOTTOM_LIP
        aligner = AlignDlib(predictor_path)
        use_dlib = True
    except Exception:
        use_dlib = False

    out_identity_dir = os.path.join(output_dir, identity)
    os.makedirs(out_identity_dir, exist_ok=True)

    fname = os.path.basename(input_path)
    out_path = os.path.join(out_identity_dir, fname)

    if os.path.exists(out_path):
        return f"SKIP: {input_path}"

    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        return f"ERROR: could not read {input_path}"

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if use_dlib:
        aligned = aligner.align(
            crop_dim, img_rgb,
            landmark_indices=INNER_EYES_AND_BOTTOM_LIP
        )
        if aligned is None:
            return f"NO_FACE: {input_path}"
        out_bgr = cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR)
    else:
        # Fallback: simple centre crop via OpenCV face detector
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) == 0:
            return f"NO_FACE: {input_path}"
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = img_bgr[y:y+h, x:x+w]
        out_bgr = cv2.resize(face, (crop_dim, crop_dim))

    cv2.imwrite(out_path, out_bgr)
    return f"OK: {out_path}"


def main():
    args = get_args()

    if not os.path.isdir(args.input_dir):
        logger.error(f"Input directory not found: {args.input_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    tasks = collect_image_paths(args.input_dir)
    if not tasks:
        logger.error("No images found in input directory.")
        sys.exit(1)

    logger.info(f"Found {len(tasks)} images across "
                f"{len(set(t[0] for t in tasks))} identities")

    worker_args = [
        (identity, path, args.output_dir,
         args.crop_dim, args.predictor_path)
        for identity, path in tasks
    ]

    n_procs = args.num_processes or cpu_count()
    logger.info(f"Processing with {n_procs} parallel workers...")

    ok = skip = no_face = error = 0
    with Pool(n_procs) as pool:
        for result in pool.imap_unordered(process_image, worker_args, chunksize=8):
            if result.startswith("OK"):
                ok += 1
            elif result.startswith("SKIP"):
                skip += 1
            elif result.startswith("NO_FACE"):
                no_face += 1
                logger.warning(result)
            else:
                error += 1
                logger.error(result)

    logger.info(
        f"Done. Processed: {ok} | Skipped: {skip} | "
        f"No face: {no_face} | Errors: {error}"
    )


if __name__ == "__main__":
    main()