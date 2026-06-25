#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# run_pipeline.sh
# End-to-end pipeline runner: preprocess → embed → train → eval
#
# Usage:
#   ./run_pipeline.sh                    # default: local Python
#   ./run_pipeline.sh --docker           # run inside Docker
#   DATA_DIR=./my_photos ./run_pipeline.sh
# ──────────────────────────────────────────────────────────────

set -euo pipefail

# ── Config (override via env vars) ────────────────────────────
DATA_DIR="${DATA_DIR:-./data}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
CROP_DIM="${CROP_DIM:-180}"
MIN_IMAGES="${MIN_IMAGES:-10}"
NUM_THREADS="${NUM_THREADS:-$(python3 -c 'import os; print(os.cpu_count())')}"
USE_DOCKER="${USE_DOCKER:-false}"
DOCKER_IMAGE="${DOCKER_IMAGE:-facial-recognition-pipeline}"

# ── Colours ───────────────────────────────────────────────────
GREEN='\033[0;32m'; CYAN='\033[0;36m'; YELLOW='\033[1;33m'; NC='\033[0m'

step() { echo -e "\n${CYAN}▶ $1${NC}"; }
ok()   { echo -e "${GREEN}✓ $1${NC}"; }
warn() { echo -e "${YELLOW}⚠ $1${NC}"; }

# ── Docker wrapper ─────────────────────────────────────────────
run_cmd() {
    if [ "$USE_DOCKER" = "true" ]; then
        docker run --rm \
            -v "$PWD":/app \
            -w /app \
            "$DOCKER_IMAGE" "$@"
    else
        python3 "$@"
    fi
}

# ── Pipeline ──────────────────────────────────────────────────
echo -e "${CYAN}"
echo "╔══════════════════════════════════════════╗"
echo "║   Facial Recognition + Emotion Pipeline  ║"
echo "╚══════════════════════════════════════════╝"
echo -e "${NC}"

step "Step 0: Download models"
python3 scripts/download_models.py

step "Step 1: Preprocess images (detect, align, crop)"
run_cmd -m facial_recognition.preprocess \
    --input-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR/intermediate" \
    --crop-dim "$CROP_DIM" \
    --num-processes "$NUM_THREADS"
ok "Preprocessing done → $OUTPUT_DIR/intermediate"

step "Step 2: Generate FaceNet embeddings"
run_cmd -m facial_recognition.embeddings \
    --input-dir "$OUTPUT_DIR/intermediate" \
    --output-dir "$OUTPUT_DIR/embeddings" \
    --min-images "$MIN_IMAGES"
ok "Embeddings saved → $OUTPUT_DIR/embeddings/embeddings.npz"

step "Step 3: Train SVM classifier"
run_cmd -m facial_recognition.train_classifier \
    --embeddings-dir "$OUTPUT_DIR/embeddings" \
    --output-dir "$OUTPUT_DIR" \
    --mode train
ok "Classifier saved → $OUTPUT_DIR/classifier.pkl"

step "Step 4: Evaluate classifier"
run_cmd -m facial_recognition.train_classifier \
    --embeddings-dir "$OUTPUT_DIR/embeddings" \
    --output-dir "$OUTPUT_DIR" \
    --mode eval

echo ""
echo -e "${GREEN}Pipeline complete!${NC}"
echo ""
echo "  Run inference on an image:"
echo "    python3 -m facial_recognition.inference --image photo.jpg --classifier $OUTPUT_DIR/classifier.pkl"
echo ""
echo "  Run live webcam:"
echo "    python3 -m facial_recognition.inference --webcam --classifier $OUTPUT_DIR/classifier.pkl"