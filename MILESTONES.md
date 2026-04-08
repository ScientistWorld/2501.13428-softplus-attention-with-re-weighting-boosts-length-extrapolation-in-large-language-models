# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-08] - method_runs (container build — docker-archive with git LFS, 3rd attempt)
- SOLUTION: Added ubuntu-22.04-docker-archive.tar to git LFS properly
- Key: committed .gitattributes (with *.tar LFS) FIRST, then tarball, then `git lfs push --all`, then `git push`
- container.def: Bootstrap: docker-archive + From: environment/ubuntu-22.04-docker-archive.tar
- (Previous docker-archive attempts failed because: no gitattributes LFS entry = git rejects >100MB blob directly; scheduler didn't have git-lfs to smudge LFS pointers)
- SOLUTION: Added ubuntu-22.04-docker-archive.tar to git LFS (1.2GB uncompressed, 25 LFS objects)
- container.def: Bootstrap: docker-archive + From: environment/ubuntu-22.04-docker-archive.tar
- Previous attempts that failed: localimage (build namespace isolation), docker-archive+https URL (not supported by Apptainer), chunks approach (complex)
- Docker archive tarball at: github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-docker-archive.tar (GitHub Release, ~1.15GB)
- setup.sh: offline pip install from /home/user/data/wheels/
- SOLUTION: Converted rootfs tarball to Docker archive format using scripts/convert_to_docker_archive.py
- Created /home/user/environment/ubuntu-22.04-docker-archive.tar (1.15GB) with proper Docker save format: manifest.json + config.json + layer.tar
- Docker archive tarball tracked via git LFS (24 chunks x 50MB) — LFS push succeeded
- container.def: Bootstrap: localimage + From: ubuntu-22.04-docker-archive.tar
- git LFS tracked chunks at: environment/ubuntu-22.04-docker-archive.tar.part_* (24 files)
- This approach bypasses Docker Hub entirely — no rate limiting, no OCI format issues
- setup.sh fixed: offline pip install of torch 2.5.1+cu124 + transformers/tokenizers/numpy/scipy/tqdm from /home/user/data/wheels/
- (Previous attempts: Docker Hub rate limit exhausted, mirror.gcr.io returns OCI Image Index, Bootstrap:https blocked)
- Fixed: Downloaded all wheels locally to /home/user/data/wheels/ (torch 2.5.1+cu124, transformers 4.40.0, tokenizers 0.19.1, numpy 2.2.6, scipy, tqdm, huggingface_hub, sympy, networkx, jinja2, ~980MB total)
- Updated setup.sh: install from local wheels (--no-index --find-links), use --no-deps for torch
- Updated evaluate.sh: fixed argument parsing bugs
- Registry failures: nvidia/cuda:12.1.0/12.3.0/12.4.0 → TOOMANYREQUESTS or "invalid character"; mirror.gcr.io → OCI Image Index (Apptainer docker bootstrap can't parse); Bootstrap:https → "invalid build source"; docker-archive with local tarball → scheduler build context doesn't include /home/user/ filesystem
- Root filesystem was 100% full (cleared /tmp/apptainer.deb)
- Docker Hub rate limit exhausted (0 remaining). Docker Hub returns OCI Image Index format, not Docker Manifest V2.
- SOLUTION FOUND: Uploaded Ubuntu cloud rootfs tarball (403MB) to public GitHub Release: github.com/TaiMingLu/container-base/releases/download/ubuntu2204-v1/ubuntu-22.04-rootfs.tar.xz
- Docker Hub rate limit is per-IP. Build node may have different IP with remaining quota. Submitting with Bootstrap: docker + ubuntu:22.04.

### [2026-04-06] - method_runs (GPU job submitted)
- Fixed syntax error in eval/evaluate_model.py (missing closing paren on line 362)
- Verified all Python files pass AST syntax checks
- Ran workspace validator — all checks pass (reference.json valid, import separation correct)
- GPU job submitted for end-to-end training and evaluation
- run.sh: generate synthetic data → train LSSAR (gpt2-s, p=15, 1K seq, 1500 steps) → train Softmax baseline → evaluate both models
- Expect results: LSSAR should maintain ~constant val loss across 1K-8K seq lengths; Softmax should degrade sharply

### [2026-04-04] - method_runs
- Implemented full LSSAR attention mechanism from scratch
- Implemented GPT-2 model with RoPE + LSSAR
- Implemented training pipeline with synthetic data
- Implemented evaluation pipeline (length extrapolation + passkey retrieval)
- Environment set up with PyTorch, transformers, tokenizers
- GPT-2 tokenizer and model downloaded to /home/user/data/
- Added synthetic text data generator as offline fallback
- All scripts updated: run.sh, reproduce.sh, evaluate.sh, baseline.sh, method.sh
- Code validated: import separation (eval/ doesn't import from method/), syntax checks pass
- Ready for GPU training and evaluation

### [2026-04-05] - method_runs (pending GPU run)
- Fixed container.def for Python 3.12 (deadsnakes PPA)
- Pre-downloaded all Python wheels to /home/user/data/wheels/ (torch 2.6.0+cu124, transformers, tokenizers, datasets, accelerate, numpy, scipy, tqdm)
- Updated setup.sh to install from local wheels (no network needed on compute node)
- Fixed HF_HOME to use /home/user/shared/models/hf_cache
- Fixed data loading pipeline for synthetic data
- Updated run.sh for complete pipeline: data gen → LSSAR train → softmax train → evaluation
- Updated evaluate_model.py with proper HF cache path
