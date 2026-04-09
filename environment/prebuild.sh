#!/bin/bash
# Download Ubuntu 22.04 Docker archive from GitHub Release.
# Runs BEFORE Apptainer build on the build node.
# CRITICAL: creates the file at the exact path Apptainer expects.

set -e

ARCHIVE="environment/ubuntu-22.04-docker-archive.tar"
URL="https://github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-docker-archive.tar"

echo "[prebuild] $(date) - Starting"
echo "[prebuild] Working directory: $(pwd)"
echo "[prebuild] Archive path: $ARCHIVE"

# Skip if valid archive exists
if [ -f "$ARCHIVE" ] && [ $(stat -c%s "$ARCHIVE" 2>/dev/null || echo 0) -gt 100000000 ]; then
    echo "[prebuild] Archive already exists ($(( $(stat -c%s "$ARCHIVE") / 1000000 ))MB), skipping"
    exit 0
fi

echo "[prebuild] Downloading Docker archive from GitHub Release (~920MB, ~20s)..."

wget -q --progress=dot:giga \
    --retry-connrefused \
    --tries=3 \
    --timeout=300 \
    -O "$ARCHIVE" \
    "$URL"

RET=$?
if [ $RET -ne 0 ]; then
    echo "[prebuild] wget FAILED (exit code $RET)"
    rm -f "$ARCHIVE"
    exit $RET
fi

SIZE=$(stat -c%s "$ARCHIVE" 2>/dev/null || echo 0)
echo "[prebuild] Download complete: $((SIZE/1000000))MB"
echo "[prebuild] $(date) - Done"
