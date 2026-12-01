#!/usr/bin/env bash
# 2026-11-30 登记：TS-h 之后的前两号候选
#   ① TS-i     = modern @ 32k 步（TS-h 训练量续推，看 modern 收益随训练量是否继续放大）
#   ② TS-h-s23 = modern @ 16k 步 seed 23（第二 seed，验 TS-h 结论的稳定性）
# 窗口外登记，wait_window 自动等窗口开跑；窗口内开跑后不中断（用户已预授权）。
# 与 TS-h 严格单变量：唯一差异 = epochs（16→32）/ seed（11→23）。
set -u
cd "$(dirname "$0")/.." || exit 1

COMMON="--arch modern --kv_heads 2 --mlp_h 410 --d 128 --layers 4 --heads 4 --block 256 --batch 16 --steps_per_epoch 1000 --lr 8e-4 --data_dir data_tiny_eos --train_bin data_tiny_eos/train.bin --threads 4"

echo "[queue] TS-i registration $(date '+%F %T')"
python -u scripts/wait_window.py --max-wait-min 2400 -- bash -c "python -u scripts/train.py --tag TS-i --seed 11 --epochs 32 $COMMON 2>&1 | tee logs/ts_i.log"
echo "[queue] TS-i rc=$? $(date '+%F %T')"

echo "[queue] TS-h-s23 registration $(date '+%F %T')"
python -u scripts/wait_window.py --max-wait-min 2400 -- bash -c "python -u scripts/train.py --tag TS-h-s23 --seed 23 --epochs 16 $COMMON 2>&1 | tee logs/ts_h_s23.log"
echo "[queue] TS-h-s23 rc=$? $(date '+%F %T')"

echo "[queue] ALL_DONE $(date '+%F %T')"
