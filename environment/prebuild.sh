#!/bin/bash
# Download pre-made Ubuntu 22.04 Docker archive from GitHub Release.
# Runs BEFORE Apptainer build on the build node.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ARCHIVE="$SCRIPT_DIR/ubuntu-22.04-docker-archive.tar"
URL="https://github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-docker-archive.tar"

echo "Prebuild: Starting at $(date)"
echo "Prebuild: Target: $ARCHIVE"

# Skip if already exists and is valid (>100MB)
if [ -f "$ARCHIVE" ] && [ $(stat -c%s "$ARCHIVE" 2>/dev/null || echo 0) -gt 100000000 ]; then
    SIZE=$(stat -c%s "$ARCHIVE")
    echo "Prebuild: Docker archive exists ($((SIZE/1000000))MB), skipping download"
    exit 0
fi

echo "Prebuild: Downloading Ubuntu 22.04 Docker archive (~920MB)..."
echo "Prebuild: URL: $URL"

# Download with progress info
curl -L --retry 3 --retry-delay 5 \
    --connect-timeout 30 \
    -w "HTTP:%{http_code} Size:%{size_download} Time:%{time_total}s Speed:%{speed_download}B/s\n" \
    "$URL" \
    -o "$ARCHIVE" 2>/dev/null

SIZE=$(stat -c%s "$ARCHIVE" 2>/dev/null || echo 0)
if [ "$SIZE" -lt 100000000 ]; then
    echo "Prebuild: ERROR - Downloaded file too small ($SIZE bytes)"
    echo "Prebuild: Removing invalid file..."
    rm -f "$ARCHIVE"
    exit 1
fi

echo "Prebuild: Download complete: $((SIZE/1000000))MB"
echo "Prebuild: Done at $(date)"
