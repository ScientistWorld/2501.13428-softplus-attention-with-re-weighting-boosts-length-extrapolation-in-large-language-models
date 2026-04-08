#!/bin/bash
# Pre-build script: no longer needed since the docker archive is committed to git.
# The build node will clone the repository and get environment/ubuntu-22.04-docker-archive.tar
# (a 1.12GB regular git blob, not an LFS pointer).
set -e
echo "Prebuild: docker archive is committed to git, no download needed."
