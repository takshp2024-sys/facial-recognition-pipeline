"""
Generate 128-dimensional face embeddings using FaceNet via DeepFace.
Saves embeddings + labels as numpy arrays for classifier training.

Usage:
    python embeddings.py --input-dir output/intermediate --output-dir output/embeddings
"""

import argparse
import logging
import os
import sys

import numpy as np
import cv2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Generate face embeddings")
    parser.add_argument("--input-dir", required=True,
                        help="Preprocessed images directory (identity subfolders)")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to save embeddings.npz")
    parser.add_argument("--min-images", type=int, default=10,
                        help="Minimum images per identity to include")
    parser.add_argument("--model", default="Facenet",
                        choices=["Facenet", "Facenet512", "ArcFace", "VGG-Face"],
                        help="DeepFace backbone model")
    return parser.parse_args()


def load_images(input_dir, min_images):
    """Load image paths grouped by identity, filtering by minimum count."""
    identity_images = {}
    supported = (".jpg", ".jpeg", ".png", ".bmp")

    for identity in sorted(os.listdir(input_dir)):
        identity_dir = os.path.join(input_dir, identity)
        if not os.path.isdir(identity_dir):
            continue
        paths = [
            os.path.join(identity_dir, f)
            for f in sorted(os.listdir(identity_dir))
            if f.lower().endswith(supported)
        ]
        if len(paths) >= min_images:
            identity_images[identity] = paths
        else:
            logger.debug(f"Skipping {identity}: only {len(paths)} images")

    return identity_images


def embed_image(img_path, model_name):
    """Return the embedding vector for a single image, or None on failure."""
    from deepface import DeepFace

    try:
        result = DeepFace.represent(
            img_path=img_path,
            model_name=model_name,
            enforce_detection=False,
            detector_backend="opencv"
        )
        if result:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        logger.warning(f"Embedding failed for {img_path}: {e}")
    return None


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    identity_images = load_images(args.input_dir, args.min_images)
    if not identity_images:
        logger.error("No identities found meeting the minimum image threshold.")
        sys.exit(1)

    logger.info(
        f"Generating embeddings for {len(identity_images)} identities "
        f"using {args.model}..."
    )

    all_embeddings = []
    all_labels = []
    label_map = {}  # int → identity name

    for idx, (identity, paths) in enumerate(sorted(identity_images.items())):
        label_map[idx] = identity
        embedded = 0
        for img_path in paths:
            emb = embed_image(img_path, args.model)
            if emb is not None:
                all_embeddings.append(emb)
                all_labels.append(idx)
                embedded += 1
        logger.info(f"  [{idx+1}/{len(identity_images)}] {identity}: "
                    f"{embedded}/{len(paths)} embedded")

    if not all_embeddings:
        logger.error("No embeddings generated.")
        sys.exit(1)

    X = np.array(all_embeddings)
    y = np.array(all_labels)

    out_path = os.path.join(args.output_dir, "embeddings.npz")
    np.savez(out_path, X=X, y=y, label_map=np.array(list(label_map.items())))
    logger.info(
        f"Saved {len(X)} embeddings ({X.shape[1]}-D) → {out_path}"
    )

    # Also save human-readable label map
    map_path = os.path.join(args.output_dir, "label_map.txt")
    with open(map_path, "w") as f:
        for k, v in sorted(label_map.items()):
            f.write(f"{k}\t{v}\n")
    logger.info(f"Label map saved → {map_path}")


if __name__ == "__main__":
    main()