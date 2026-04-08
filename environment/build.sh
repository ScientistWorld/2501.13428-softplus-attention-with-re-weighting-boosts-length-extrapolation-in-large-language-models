#!/bin/bash
# Pre-build wrapper: download the docker-archive tarball from GitHub Release,
# then run apptainer build with the local file.
# This ensures the actual tarball content is available even if git LFS smudge fails.

set -e
cd /home/user/environment

TARBALL="ubuntu-22.04-docker-archive.tar"
URL="https://github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-docker-archive.tar"

if [ ! -f "$TARBALL" ] || [ $(stat -c%s "$TARBALL") -lt 1000 ]; then
    echo "Downloading docker-archive tarball from GitHub Release..."
    curl -L -o "$TARBALL" "$URL"
    echo "Downloaded: $(du -sh '$TARBALL')"
else
    echo "Docker archive already exists: $(du -sh '$TARBALL')"
fi

# Now run apptainer build with the local docker-archive file
# Update container.def to use local path
sed -i 's|From: https://github.com/.*/ubuntu-22.04-docker-archive.tar|From: environment/ubuntu-22.04-docker-archive.tar|' /home/user/environment/container.def

echo "Running apptainer build..."
apptainer build /home/user/environment/container.sif /home/user/environment/container.def