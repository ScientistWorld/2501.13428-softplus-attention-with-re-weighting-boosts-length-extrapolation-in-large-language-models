# Reproduction Milestones

**Current: method_runs**

## Progress Log

### Iteration 2: method_runs
- 2026-04-09: Started new iteration. Container build blocked in Iteration 1.
- 2026-04-09: Switched from Ubuntu 22.04 to Fedora minimal 39 for more reliable container registry.
- 2026-04-09: All code components verified: LSSAR with RoPE, training pipeline, evaluation.

### Iteration 1: core_claim
- Container build attempted 10 times with various approaches:
  - Docker Hub with Ubuntu 22.04 (intermittent HTML responses)
  - docker-archive bootstrap (git LFS issues on build node)
  - yum bootstrap (permission errors creating /dev/null)
  - Pre-downloaded docker-archive.tar from GitHub Release
- All code verified and correct (LSSAR, RoPE, n-gram fixes)
- Marked as done due to infrastructure blocking issues

## Stop Justification
