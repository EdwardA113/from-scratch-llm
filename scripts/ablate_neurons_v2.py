"""神经元激活消融 v2 —— 按"删除的激活总量"对齐。

v1 的错误见同目录 ablate_neurons.py 里已跑出的结果：全局分位数直接比较，
删弱 75% 的 activation mass 是删强 3.2% 的 3.1 倍，两者不可比；
且全局阈值等于砍掉 3/4 的神经元容量。

v2：
  1. 先定强删比例 3.2%，算出它抹掉的 activation mass（target）
  2. 再从最弱的激活往上累积，删到同样的 mass —— 数量会远多于 3.2%
  3. 两个条件删除的"信号总量"相同，唯一差别是删的是强信号还是弱信号
"""
import json
import numpy as np
import torch
from transformers import GPT2LMHeadModel

CKPT = "models/P0-d"
VAL = "data/val.bin"
BLOCK, NBATCH = 256, 32

model = GPT2LMHeadModel.from_pretrained(CKPT).eval()
data = np.memmap(VAL, dtype=np.uint16, mode="r")
batch = torch.from_numpy(np.asarray(data[:NBATCH * BLOCK]).astype(np.int64)).view(NBATCH, BLOCK)
batches = [batch[i:i + 8] for i in range(0, NBATCH, 8)]

collect = []


def mk_hook(q, mode):
    def f(mod, inp, out):
        if q is not None:
            a = out.abs()
            out = out.masked_fill(a < q, 0.0) if mode == "weak" else out.masked_fill(a > q, 0.0)
        collect.append(out.detach().flatten())
        return out
    return f


def run(q=None, mode="weak"):
    collect.clear()
    hs = [blk.register_forward_hook(mk_hook(q, mode)) for blk in model.transformer.h]
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in batches:
            o = model(b, labels=b)
            tot += o.loss.item() * b.numel()
            n += b.numel()
    for h in hs:
        h.remove()
    return tot / n


base = run()
vals = torch.cat(collect).abs()

q_strong = vals.quantile(1 - 0.032)
target = vals[vals > q_strong].sum().item()

srt, _ = vals.sort()
cum = srt.cumsum(0)
idx = int((cum >= target).nonzero()[0])
q_weak = srt[idx].item()
frac_weak = (idx + 1) / srt.numel()

loss_weak = run(q_weak, "weak")
loss_strong = run(q_strong, "strong")

d_weak = loss_weak - base
d_strong = loss_strong - base
ratio = d_weak / max(d_strong, 1e-9)

res = {
    "model": CKPT,
    "alignment": "mass-matched（两条件删除的 activation 总量相同）",
    "base_loss": round(base, 4),
    "delete_strongest_3.2pct": {
        "fraction_of_values": 0.032,
        "loss": round(loss_strong, 4),
        "delta": round(d_strong, 4),
    },
    "delete_weakest_same_mass": {
        "fraction_of_values": round(frac_weak, 3),
        "loss": round(loss_weak, 4),
        "delta": round(d_weak, 4),
    },
    "strong_over_weak": round(d_strong / max(d_weak, 1e-9), 2),
}
print(json.dumps(res, indent=2, ensure_ascii=False))
if d_strong > d_weak * 3:
    print(f"\n结论：同等激活量下删强激活的伤害是删弱的 {d_strong/max(d_weak,1e-9):.1f} 倍 → 支持'影响集中于强激活'")
elif d_weak > d_strong * 3:
    print(f"\n结论：反而删弱激活更伤（{d_weak/max(d_strong,1e-9):.1f} 倍）→ 不支持该断言")
else:
    print(f"\n结论：两者同量级（强/弱 = {d_strong/max(d_weak,1e-9):.1f}）→ 无明确不对称")
with open("evidence/ablation_neurons_v2.json", "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
