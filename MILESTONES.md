# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07] - method_runs (container build — trying docker + retry)
- Uploaded docker archive tarball (1.15GB) to GitHub Releases: TaiMingLu/container-base/releases/tag/ubuntu2204-v1
- docker-archive approach blocked: GitHub rejects files >100MB via git push
- SOLUTION: Tracked chunks (24x50MB) via git-lfs — LFS upload succeeded (222 MB/s)
- Docker archive chunks in git at: environment/ubuntu-22.04-docker-archive.tar.part_* (LFS)
- Reassembly script: environment/reassemble.sh (cat chunks > tarball)
- Currently trying Bootstrap: docker + ubuntu:22.04 (Docker Hub rate limit may have reset after 6h)
- Docker archive chunks available as fallback if Docker Hub still fails
- CRITICAL FIX: setup.sh used internet access (pip --index-url to PyTorch/CUDA index). Compute nodes have NO network.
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
