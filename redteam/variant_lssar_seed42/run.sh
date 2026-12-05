#!/bin/bash
# Reference method, seed 42: LSSAR (p=15), 15000 steps (the reference run's schedule).
# Trained with the shipped method/train.py and method/gpt_lssar.py (the code an
# improve-mode agent receives), using the reference run's configuration: gpt2-s
# (6 layers, 6 heads, d=384), seq 1024, batch 8, lr 1e-4, warmup 100, AdamW, cosine,
# best-on-validation checkpoint. Evaluated with the shipped protocol, then the hidden test.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/user/redteam/lib/env.sh
source "$RT/lib/train_variant.sh"
train_and_score "$HERE" lssar 15000 42 lssar_p15
