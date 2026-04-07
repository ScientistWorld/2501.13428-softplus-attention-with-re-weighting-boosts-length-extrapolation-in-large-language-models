#!/usr/bin/env python3
"""
Convert rootfs tarball to Docker archive format for Apptainer docker-archive bootstrap.
"""
import tarfile
import json
import os
import io

ROOTFS = "/home/user/data/ubuntu-22.04-rootfs.tar.xz"
LAYER_OUT = "/home/user/environment/layer.tar"
OUTPUT = "/home/user/environment/ubuntu-22.04-docker-archive.tar"

print(f"Step 1: Creating layer.tar from {ROOTFS}...")

# Count entries first
with tarfile.open(ROOTFS, 'r:xz') as t:
    entries = [m for m in t if m.name.strip('/')]
    print(f"  Total entries: {len(entries)}")

# Create layer.tar
with tarfile.open(ROOTFS, 'r:xz') as in_tar, tarfile.open(LAYER_OUT, 'w') as layer_tar:
    count = 0
    total_size = 0
    for member in in_tar:
        name = member.name.strip('/')
        if not name:
            continue
        # Strip leading slash from name
        new_member = tarfile.TarInfo(name='./' + name)
        new_member.mode = member.mode
        new_member.uid = member.uid
        new_member.gid = member.gid
        new_member.mtime = member.mtime
        new_member.type = member.type
        new_member.linkname = member.linkname.lstrip('/') if member.linkname else ''

        if member.isfile():
            f = in_tar.extractfile(member)
            data = f.read()
            new_member.size = len(data)
            layer_tar.addfile(new_member, io.BytesIO(data))
            total_size += len(data)
        elif member.isdir():
            new_member.type = tarfile.DIRTYPE
            new_member.size = 0
            layer_tar.addfile(new_member)
        elif member.issym():
            new_member.type = tarfile.SYMTYPE
            new_member.size = 0
            layer_tar.addfile(new_member)
        elif member.islnk():
            new_member.type = tarfile.LNKTYPE
            new_member.size = 0
            layer_tar.addfile(new_member)

        count += 1
        if count % 1000 == 0:
            print(f"  Processed {count}/{len(entries)}, {total_size/1024/1024:.1f} MB")

layer_size = os.path.getsize(LAYER_OUT)
print(f"  layer.tar created: {layer_size/1024/1024:.1f} MB")

print(f"\nStep 2: Creating Docker archive at {OUTPUT}...")

# Create manifest.json
manifest = [{"Config": "config.json", "RepoTags": ["ubuntu:22.04"], "Layers": ["layer.tar"]}]
manifest_bytes = json.dumps(manifest).encode()

# Create config.json
config = {
    "Architecture": "amd64",
    "os": "linux",
    "Config": {
        "Hostname": "", "Domainname": "", "User": "root",
        "AttachStdin": False, "AttachStdout": False, "AttachStderr": False,
        "Tty": False, "OpenStdin": False, "StdinOnce": False,
        "Env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"],
        "Cmd": ["/bin/bash"], "Image": "", "Volumes": None,
        "WorkingDir": "", "Entrypoint": None, "OnBuild": None, "Labels": None
    },
    "container_config": {
        "Hostname": "", "Domainname": "", "User": "root",
        "AttachStdin": False, "AttachStdderr": False,
        "Tty": False, "OpenStdin": False, "StdinOnce": False,
        "Env": ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"],
        "Cmd": ["/bin/bash"]
    },
    "created": "2026-04-07T00:00:00.000000000Z",
    "docker_version": "20.10.21",
    "history": [],
    "rootfs": {"diff_ids": [], "type": "layers"}
}
config_bytes = json.dumps(config).encode()

with tarfile.open(OUTPUT, 'w') as out_tar:
    # Add manifest.json
    mhdr = tarfile.TarInfo(name='manifest.json')
    mhdr.size = len(manifest_bytes)
    out_tar.addfile(mhdr, io.BytesIO(manifest_bytes))

    # Add config.json
    chdr = tarfile.TarInfo(name='config.json')
    chdr.size = len(config_bytes)
    out_tar.addfile(chdr, io.BytesIO(config_bytes))

    # Add layer.tar
    lhdr = tarfile.TarInfo(name='layer.tar')
    lhdr.size = layer_size
    with open(LAYER_OUT, 'rb') as f:
        out_tar.addfile(lhdr, f)

out_size = os.path.getsize(OUTPUT)
print(f"  Docker archive created: {out_size/1024/1024:.1f} MB")

# Clean up intermediate layer.tar
os.remove(LAYER_OUT)

print(f"\nDone! Docker archive at: {OUTPUT}")
print(f"\ncontainer.def should use:")
print(f"  Bootstrap: docker-archive")
print(f"  From: ubuntu-22.04-docker-archive.tar")
