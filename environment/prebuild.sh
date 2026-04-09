#!/bin/bash
# Prebuild: Download Ubuntu rootfs tar from Ubuntu cloud images CDN

set -e

echo "[prebuild] Starting prebuild..."

TAR_URL="https://cloud-images.ubuntu.com/minimal/releases/jammy/release/ubuntu-22.04-minimal-cloudimg-amd64-root.tar.xz"
TAR_FILE="/home/user/environment/ubuntu-22.04-minimal-cloudimg-amd64-root.tar.xz"
UNTAR_FILE="/home/user/environment/ubuntu-22.04-rootfs.tar"

# Check if we already have a usable tar
if [ -f "$UNTAR_FILE" ]; then
    SIZE=$(stat -c%s "$UNTAR_FILE" 2>/dev/null || echo "0")
    if [ "$SIZE" -gt 50000000 ]; then
        echo "[prebuild] Found existing rootfs tar: $SIZE bytes - using it"
        exit 0
    fi
fi

if [ -f "$TAR_FILE" ]; then
    SIZE=$(stat -c%s "$TAR_FILE" 2>/dev/null || echo "0")
    echo "[prebuild] Found compressed tar: $SIZE bytes"
fi

# Download from Ubuntu cloud images
echo "[prebuild] Downloading Ubuntu 22.04 minimal cloud image..."
curl -fSL --connect-timeout 30 --retry 3 --retry-delay 5 \
    "$TAR_URL" \
    -o "$TAR_FILE" 2>&1 | tail -5

if [ -f "$TAR_FILE" ]; then
    SIZE=$(stat -c%s "$TAR_FILE" 2>/dev/null || echo "0")
    echo "[prebuild] Downloaded: $SIZE bytes"

    echo "[prebuild] Decompressing..."
    xz -d -f "$TAR_FILE" 2>&1
    if [ -f "$TAR_FILE" ]; then
        mv "$TAR_FILE" "$UNTAR_FILE"
    fi
    # xz adds .xz extension removal
    UNTARRED="${TAR_FILE%.xz}"
    if [ -f "$UNTARRED" ]; then
        mv "$UNTARRED" "$UNTAR_FILE"
    fi

    if [ -f "$UNTAR_FILE" ]; then
        FINAL_SIZE=$(stat -c%s "$UNTAR_FILE" 2>/dev/null || echo "0")
        echo "[prebuild] Decompressed tar ready: $FINAL_SIZE bytes"
    else
        echo "[prebuild] ERROR: Decompression failed"
    fi
else
    echo "[prebuild] ERROR: Download failed"
fi

echo "[prebuild] Prebuild complete"
ls -lh /home/user/environment/*.tar* 2>/dev/null || echo "No tar files found"
