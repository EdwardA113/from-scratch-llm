#!/usr/bin/env bash
# TS-g：16k 步、data_tiny_eos、不开 doc_mask —— 补齐 16k 档 2x2，隔离 EOS vs mask
cd "$(dirname "$0")/.." || exit 1
python -u scripts/wait_window.py -- python -u scripts/train.py \
  --tag TS-g --seed 11 --d 128 --layers 4 --heads 4 --block 256 --batch 16 \
  --steps_per_epoch 1000 --epochs 16 --lr 8e-4 \
  --data_dir data_tiny_eos --train_bin data_tiny_eos/train.bin \
  --save_every 0 --threads 4
rc=$?
echo "[TS-g] rc=$rc  $(date '+%F %T')"
