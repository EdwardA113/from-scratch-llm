"""验证"严格 checkpoint 能无损续训"——Day 4 的核心论断。

设计：同一次训练走两条路
  A：0 -> 400 步一口气跑完
  B：0 -> 200 步，存档（权重+优化器+步数+双 RNG），再从存档 200 -> 400
如果存档真的完整，两条路的最终权重应逐位相同、loss 序列同段相同。

若只存权重，AdamW 动量归零会让 B 的后半段和 A 明显分叉——这个脚本就是为了
把这种分叉测出来，而不是靠"能加载、能出数"来假装成功。
"""
import argparse
import sys

import torch

sys.path.insert(0, "scripts")
sys.setrecursionlimit(10000)

V = 129
TPATH = "data/train_b.bin"
BLOCK, BATCH = 128, 4
MAX_IT, WARM = 400, 20
LR = 1e-3


def build(seed=0):
    from train import GPT, BinLoader, lr_at  # noqa: F401
    torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.set_num_threads(4)
    m = GPT(V, 64, 2, 4, BLOCK, 0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    loader = BinLoader(TPATH, BLOCK, BATCH, seed=seed + 7)
    return m, opt, loader


def run(m, opt, loader, n):
    from train import lr_at
    losses = []
    for _ in range(n):
        it = RUN.it
        for gp in opt.param_groups:
            gp["lr"] = lr_at(it, MAX_IT, LR, WARM)
        x, y, d = loader.get()
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y, d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        RUN.it += 1
        losses.append(loss.item())
    return losses


class RUN:
    it = 0


def snap(m, opt, loader):
    return {
        "model": {k: v.clone() for k, v in m.state_dict().items()},
        "optimizer": opt.state_dict(),
        "it": RUN.it,
        "np": loader.rng.bit_generator.state,
        "torch": torch.get_rng_state().clone(),
    }


def restore(m, opt, loader, s):
    m.load_state_dict(s["model"])
    opt.load_state_dict(s["optimizer"])
    RUN.it = s["it"]
    loader.rng.bit_generator.state = s["np"]
    torch.set_rng_state(s["torch"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=200)
    args = ap.parse_args()

    # ---- A：一口气 400 步 ----
    RUN.it = 0
    mA, oA, lA = build(0)
    la = run(mA, oA, lA, MAX_IT)
    print(f"A  连续跑完 {MAX_IT} 步  首 {la[0]:.4f}  末 {la[-1]:.4f}")

    # ---- B：200 步 -> 存档 -> 恢复 -> 再 200 步 ----
    RUN.it = 0
    MB, oB, lB = build(0)
    lb1 = run(MB, oB, lB, args.split)
    s = snap(MB, oB, lB)

    # 模拟"新进程"：重建对象，只从存档恢复
    RUN.it = 0
    MC, oC, lC = build(999)          # 故意用不同 seed，证明靠存档而非初始化
    restore(MC, oC, lC, s)
    lb2 = run(MC, oC, lC, MAX_IT - args.split)
    lb = lb1 + lb2
    print(f"B  {args.split} 步后存档，恢复再跑 {MAX_IT-args.split} 步  末 {lb[-1]:.4f}")

    same = all(torch.equal(mA.state_dict()[k], MC.state_dict()[k]) for k in mA.state_dict())
    maxdiff = max((mA.state_dict()[k] - MC.state_dict()[k]).abs().max().item()
                  for k in mA.state_dict())
    tail_a, tail_b = la[args.split:], lb2
    loss_max = max(abs(a - b) for a, b in zip(tail_a, tail_b))

    print()
    print(f"最终权重逐位相同 : {'是' if same else '否'}")
    print(f"最大权重偏差     : {maxdiff:.3e}")
    print(f"恢复后 loss 最大偏差: {loss_max:.3e}")
    print()

    if same and loss_max < 1e-6:
        print("结论：存档完整，续训与不间断训练数值等价（Day 4 达标）")
        return 0
    if loss_max < 1e-5:
        print("结论：接近等价，仅有浮点累加误差（可接受）")
        return 0
    print("结论：FAIL —— 恢复后走了另一条路，存档缺东西")
    return 1


if __name__ == "__main__":
    sys.exit(main())
