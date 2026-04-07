#!/bin/bash
# Reassemble docker-archive tarball from git-lfs chunks before apptainer build.
# This script must run BEFORE 'apptainer build' reads container.def's docker-archive source.
set -e
CHUNK_DIR="$(dirname "$0")"
ARCHIVE="$CHUNK_DIR/ubuntu-22.04-docker-archive.tar"
PATTERN="$CHUNK_DIR/ubuntu-22.04-docker-archive.tar.part_*"

if [ ! -f "$ARCHIVE" ]; then
    echo "Reassembling docker-archive from chunks..."
    cat $PATTERN > "$ARCHIVE"
    echo "Done: $ARCHIVE ($(du -sh "$ARCHIVE" | cut -f1))"
else
    echo "Docker archive already exists: $ARCHIVE"
fi
