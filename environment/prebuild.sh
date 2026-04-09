#!/bin/bash
# Download Ubuntu rootfs from GitHub and create Docker archive tar.
# Runs BEFORE Apptainer build on the build node.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOTFS="$SCRIPT_DIR/ubuntu-22.04-rootfs.tar.xz"
ARCHIVE="$SCRIPT_DIR/ubuntu-22.04-docker-archive.tar"

# Skip if archive already exists and is valid
if [ -f "$ARCHIVE" ] && [ $(stat -c%s "$ARCHIVE" 2>/dev/null || echo 0) -gt 1000000 ]; then
    echo "Prebuild: Docker archive exists, skipping"
    exit 0
fi

echo "Prebuild: Downloading Ubuntu 22.04 rootfs..."
curl -sSL --retry 3 --retry-delay 5 \
    "https://github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-rootfs.tar.xz" \
    -o "$ROOTFS"

echo "Prebuild: Creating Docker archive..."
python3 << 'PYEOF'
import os, json, subprocess, hashlib, shutil

rootfs = os.environ['ROOTFS']
archive = os.environ['ARCHIVE']
tmpdir = os.environ.get('TMPDIR', '/tmp') + '/docker_build_' + str(os.getpid())
os.makedirs(tmpdir, exist_ok=True)

# Extract rootfs
subprocess.run(['tar', '-xf', rootfs, '-C', tmpdir], check=True)

# Get layer diff_id from rootfs tar header
result = subprocess.run(
    ['tar', '-tvf', rootfs],
    capture_output=True, text=True
)
# Find the last entry's device-major:device-minor:inode to create a diff_id
# Actually, let's compute a hash of the layer
layer_hash = hashlib.sha256()
with open(rootfs, 'rb') as f:
    while True:
        chunk = f.read(8192)
        if not chunk:
            break
        layer_hash.update(chunk)
diff_id = 'sha256:' + layer_hash.hexdigest()

# Create config.json
config = {
    'architecture': 'amd64',
    'config': {
        'Hostname': '', 'Domainname': '', 'User': '',
        'AttachStdin': False, 'AttachStdout': False, 'AttachStderr': False,
        'Tty': False, 'OpenStdin': False, 'StdinOnce': False,
        'Env': ['PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'],
        'Cmd': ['/bin/bash'],
        'Image': '', 'Volumes': None, 'WorkingDir': '',
        'Entrypoint': None,
        'Labels': {'distro': 'ubuntu', 'version': '22.04'},
        'StopSignal': 'SIGTERM'
    },
    'created': '1970-01-01T00:00:00Z',
    'docker_version': '20.10.21',
    'history': [{'created': '1970-01-01T00:00:00Z', 'created_by': 'import'}],
    'os': 'linux',
    'rootfs': {'type': 'layers', 'diff_ids': [diff_id]}
}

config_bytes = json.dumps(config, separators=(',', ':')).encode()
config_hash = hashlib.sha256(config_bytes).hexdigest()

with open(os.path.join(tmpdir, 'config.json'), 'wb') as f:
    f.write(config_bytes)

# Create manifest.json
manifest = [{'Config': 'config.json', 'Layers': ['layer.tar'], 'RepoTags': ['ubuntu:22.04']}]
with open(os.path.join(tmpdir, 'manifest.json'), 'w') as f:
    json.dump(manifest, f)

# Create layer.tar from extracted rootfs (exclude special dirs)
subprocess.run([
    'tar', '-cf', os.path.join(tmpdir, 'layer.tar'),
    '-C', tmpdir, '--exclude=proc', '--exclude=sys', '--exclude=dev',
    '--exclude=run', '--exclude=tmp', '--exclude=lost+found', '.'
], check=True)

# Assemble docker-archive.tar
if os.path.exists(archive):
    os.remove(archive)
subprocess.run([
    'tar', '-cf', archive,
    '-C', tmpdir, 'manifest.json', 'config.json', 'layer.tar'
], check=True)

shutil.rmtree(tmpdir)
print(f'Prebuild: Docker archive created: {os.path.getsize(archive)} bytes')
PYEOF

# Clean up rootfs
rm -f "$ROOTFS"
echo "Prebuild: Done"
