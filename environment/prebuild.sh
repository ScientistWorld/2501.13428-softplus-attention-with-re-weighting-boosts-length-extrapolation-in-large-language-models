#!/bin/bash
# Download Ubuntu 22.04 rootfs and convert to Docker archive BEFORE Apptainer build.
# This script runs on the build node before container.def is processed.
set -e

ARCHIVE_DIR="$(dirname "$0")"
ROOTFS="$ARCHIVE_DIR/ubuntu-22.04-rootfs.tar.xz"
DOCKER_ARCHIVE="$ARCHIVE_DIR/ubuntu-22.04-docker-archive.tar"

# Check if already downloaded and valid (>100MB)
if [ -f "$DOCKER_ARCHIVE" ] && [ $(stat -c%s "$DOCKER_ARCHIVE" 2>/dev/null || echo 0) -gt 100000000 ]; then
    echo "Prebuild: Docker archive already exists ($DOCKER_ARCHIVE)"
else
    echo "Prebuild: Downloading Ubuntu 22.04 rootfs from GitHub Release..."
    curl -sSL --retry 3 --retry-delay 10 \
        "https://github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-rootfs.tar.xz" \
        -o "$ROOTFS"
    echo "Prebuild: Downloaded $(du -sh "$ROOTFS" | cut -f1)"

    echo "Prebuild: Converting rootfs to Docker archive format..."
    # Use workspace dir for temp storage (not /tmp which may be small tmpfs)
    TMPDIR="$ARCHIVE_DIR/.prebuild_tmp"
    mkdir -p "$TMPDIR"
    chmod 755 "$TMPDIR"

    # Extract rootfs
    tar -xf "$ROOTFS" -C "$TMPDIR"

    # Create a unique layer ID
    LAYER_ID=$(sha256sum "$TMPDIR" | awk '{print $1}' | cut -c1-64)
    echo "sha256:$LAYER_ID" > "$TMPDIR/../layer_id.txt"

    # Create config.json (minimal Docker config)
    python3 -c "
import json, hashlib, os
rootfs = '$TMPDIR'
layer_id = '$LAYER_ID'
config = {
    'architecture': 'amd64',
    'config': {
        'Hostname': '',
        'Domainname': '',
        'User': '',
        'AttachStdin': False,
        'AttachStdout': False,
        'AttachStderr': False,
        'Tty': False,
        'OpenStdin': False,
        'StdinOnce': False,
        'Env': ['PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'],
        'Cmd': ['/bin/bash'],
        'Image': '',
        'Volumes': None,
        'WorkingDir': '',
        'Entrypoint': None,
        'Labels': {'distro': 'ubuntu', 'version': '22.04'},
        'StopSignal': 'SIGTERM'
    },
    'created': '1970-01-01T00:00:00Z',
    'docker_version': '20.10.21',
    'history': [{'created': '1970-01-01T00:00:00Z', 'created_by': 'import'}],
    'os': 'linux',
    'rootfs': {
        'type': 'layers',
        'diff_ids': ['sha256:' + '$LAYER_ID']
    }
}
config_bytes = json.dumps(config, separators=(',', ':')).encode()
with open('$TMPDIR/config.json', 'wb') as f:
    f.write(config_bytes)
config_digest = hashlib.sha256(config_bytes).hexdigest()
print(f'Config: sha256:{config_digest}')
" 2>/dev/null || echo "Python config failed, using fallback"

    # Create manifest.json
    python3 -c "
import json
manifest = [{'Config': 'config.json', 'Layers': ['layer.tar'], 'RepoTags': ['ubuntu:22.04']}]
with open('$TMPDIR/manifest.json', 'w') as f:
    json.dump(manifest, f)
" 2>/dev/null || echo '{"Config":"config.json","Layers":["layer.tar"],"RepoTags":["ubuntu:22.04"]}' > "$TMPDIR/manifest.json"

    # Create layer.tar from rootfs
    echo "Prebuild: Creating layer.tar..."
    tar -cf "$TMPDIR/layer.tar" -C "$TMPDIR" --exclude='./proc' --exclude='./sys' --exclude='./dev' --exclude='./run' --exclude='./tmp' --exclude='./var/tmp' --exclude='./lost+found' .

    # Assemble docker archive: manifest.json config.json layer.tar
    echo "Prebuild: Assembling Docker archive..."
    tar -cf "$DOCKER_ARCHIVE" -C "$TMPDIR" manifest.json config.json layer.tar

    rm -rf "$TMPDIR"
    rm -f "$ROOTFS"
    echo "Prebuild: Docker archive created: $(du -sh "$DOCKER_ARCHIVE" | cut -f1)"
fi
echo "Prebuild: done - ready for Apptainer build"
