FROM python:3.10-slim

# System dependencies for OpenCV, Dlib, and cmake
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libopenblas-dev \
    liblapack-dev \
    libx11-dev \
    libgtk-3-dev \
    libboost-python-dev \
    libboost-system-dev \
    libboost-filesystem-dev \
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY facial_recognition/ ./facial_recognition/
COPY scripts/ ./scripts/

# Download Dlib shape predictor at build time
RUN python scripts/download_models.py

# Default: show help
CMD ["python", "-m", "facial_recognition.inference", "--help"]