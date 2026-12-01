#!/usr/bin/env bash
# 2026-11-17 队列：TS-e（参数配平深度对照）→ TS-f（16k 步 doc_mask，对齐 TS-b）
# 两条都在计算窗口内自动开跑；窗口内开跑后不中断（用户已预先接受）。
set -u
cd D:/HeyueWorkspace/projects/from-scratch-llm || exit 1

COMMON="--seed 11 --block 256 --batch 16 --steps_per_epoch 1000 --lr 8e-4 --data_dir data_tiny_eos --train_bin data_tiny_eos/train.bin --doc_mask"

echo "[queue] TS-e start-registration $(date +%H:%M)"
python scripts/wait_window.py -- bash -c "python -u scripts/train.py --epochs 8 --d 96 --layers 8 --heads 4 --tag TS-e $COMMON 2>&1 | tee logs/ts_e.log"
echo "[queue] TS-e rc=$? at $(date +%H:%M)"

echo "[queue] TS-f start-registration $(date +%H:%M)"
python scripts/wait_window.py -- bash -c "python -u scripts/train.py --epochs 16 --d 128 --layers 4 --heads 4 --tag TS-f $COMMON 2>&1 | tee logs/ts_f.log"
echo "[queue] TS-f rc=$? at $(date +%H:%M)"

echo "[queue] ALL_DONE $(date +%H:%M)"
