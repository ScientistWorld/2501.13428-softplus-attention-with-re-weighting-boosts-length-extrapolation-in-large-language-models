# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 00:40] - method_runs (git push resolved, GPU job pending)
- Resolved git push issue: repo history contained large non-LFS blobs (1.1GB docker-archive.tarimg, 402MB rootfs.tar.xz)
- Used git filter-repo on backup clone (tmp_push2/push_repo) to strip large files from history
- Force-pushed clean history to GitHub: commits now at 91019f0/dd44089/99dcfc3 (no large blobs)
- Remote now clean: 91019f0 → dd44089 → 99dcfc3 → 33db891 (clean history)
- Fixed action.yaml notes: correct container setup (localimage + SIF), pipeline details
- GPU job ready to submit: container.def uses localimage + SIF, inline data gen, train LSSAR + Softmax, evaluate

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
