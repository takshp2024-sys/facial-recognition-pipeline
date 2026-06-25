"""
Train an SVM classifier on face embeddings and evaluate accuracy.

Usage:
    # Train
    python train_classifier.py --embeddings-dir output/embeddings --output-dir output --mode train

    # Evaluate
    python train_classifier.py --embeddings-dir output/embeddings --output-dir output --mode eval
"""

import argparse
import logging
import os
import pickle
import sys

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, Normalizer
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser(description="Train / evaluate face classifier")
    parser.add_argument("--embeddings-dir", required=True,
                        help="Directory containing embeddings.npz and label_map.txt")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to save classifier.pkl")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fraction of data held out for evaluation")
    parser.add_argument("--kernel", default="linear",
                        choices=["linear", "rbf", "poly"],
                        help="SVM kernel")
    parser.add_argument("--C", type=float, default=1.0,
                        help="SVM regularisation parameter")
    return parser.parse_args()


def load_embeddings(embeddings_dir):
    npz_path = os.path.join(embeddings_dir, "embeddings.npz")
    if not os.path.exists(npz_path):
        logger.error(f"embeddings.npz not found in {embeddings_dir}")
        sys.exit(1)

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]
    y = data["y"]

    # Load human-readable label map
    label_map = {}
    map_path = os.path.join(embeddings_dir, "label_map.txt")
    if os.path.exists(map_path):
        with open(map_path) as f:
            for line in f:
                idx, name = line.strip().split("\t", 1)
                label_map[int(idx)] = name

    return X, y, label_map


def train(X, y, label_map, output_dir, test_size, kernel, C):
    """Train SVM classifier and save to disk."""
    # L2-normalise embeddings (important for cosine-like separation)
    normalizer = Normalizer(norm="l2")
    X_norm = normalizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=test_size, random_state=42, stratify=y
    )

    logger.info(
        f"Training SVM ({kernel} kernel, C={C}) on "
        f"{len(X_train)} samples, {len(label_map)} identities..."
    )

    clf = SVC(kernel=kernel, C=C, probability=True)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Validation accuracy: {acc*100:.1f}%")
    print("\nPer-identity report:")
    print(classification_report(
        y_test, y_pred,
        target_names=[label_map.get(i, str(i)) for i in sorted(label_map)]
    ))

    # Save classifier + normalizer + label map
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "classifier.pkl")
    payload = {
        "classifier": clf,
        "normalizer": normalizer,
        "label_map": label_map
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    logger.info(f"Classifier saved → {out_path}")
    return acc


def evaluate(X, y, label_map, output_dir):
    """Load saved classifier and report accuracy."""
    clf_path = os.path.join(output_dir, "classifier.pkl")
    if not os.path.exists(clf_path):
        logger.error(f"No classifier found at {clf_path}. Run --mode train first.")
        sys.exit(1)

    with open(clf_path, "rb") as f:
        payload = pickle.load(f)

    clf = payload["classifier"]
    normalizer = payload["normalizer"]

    X_norm = normalizer.transform(X)
    y_pred = clf.predict(X_norm)
    acc = accuracy_score(y, y_pred)

    logger.info(f"Full-dataset accuracy: {acc*100:.1f}%")
    print("\nPer-identity report:")
    print(classification_report(
        y, y_pred,
        target_names=[label_map.get(i, str(i)) for i in sorted(label_map)]
    ))
    return acc


def main():
    args = get_args()
    X, y, label_map = load_embeddings(args.embeddings_dir)
    logger.info(f"Loaded {len(X)} embeddings, {len(label_map)} identities")

    if args.mode == "train":
        train(X, y, label_map, args.output_dir,
              args.test_size, args.kernel, args.C)
    else:
        evaluate(X, y, label_map, args.output_dir)


if __name__ == "__main__":
    main()