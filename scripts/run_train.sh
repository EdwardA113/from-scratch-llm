#!/usr/bin/env bash
# 双亲训练（串行，避免 CPU 抢占）：两个不同随机种子的同构个体
set -u
cd /d/HeyueWorkspace/projects/from-scratch-llm
mkdir -p logs
rm -rf models/SMOKE

for spec in "P0-a 1" "P0-b 2"; do
  set -- $spec
  tag=$1; seed=$2
  echo "=== $tag (seed=$seed) start $(date +%H:%M:%S) ==="
  python -u scripts/train.py --tag "$tag" --seed "$seed" --epochs 8 --steps_per_epoch 600 \
    > "logs/$tag.log" 2>&1
  echo "=== $tag end $(date +%H:%M:%S) rc=$? ==="
done
echo "ALL_DONE"
