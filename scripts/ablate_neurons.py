"""神经元激活消融：验证"影响集中在大激活"这一断言。

对 (P0-d, 4 层 char GPT) 的每个 MLP 神经元：
  - 删掉最弱 75% 的激活  → loss 应该几乎不变
  - 删掉最强 3.2% 的激活  → loss 应该大幅恶化
这是 Evidence Press 对 Cammarata 一文所做的消融，在被审计的 TinyStories 4 层模型上得到
+0.037 vs +2.030 的对比。我们用自己的模型独立复一遍。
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
need = NBATCH * BLOCK
batch = torch.from_numpy(np.asarray(data[:need]).astype(np.int64)).view(NBATCH, BLOCK)
batches = [batch[i:i + 8] for i in range(0, NBATCH, 8)]


def run(mask_q=None, keep_dir="weak"):
    """mask_q: 分位数阈值。keep_dir='weak' 删低于阈值, 'strong' 删高于阈值。"""
    def mk_hook(i):
        def f(mod, inp, out):
            nonlocal mask_q
            if mask_q is not None:
                a = out.abs()
                if keep_dir == "weak":
                    out = out.masked_fill(a < mask_q, 0.0)
                else:
                    out = out.masked_fill(a > mask_q, 0.0)
            collect.append(out.detach().flatten())
            return out
        return f

    collect = []
    hs = [blk.register_forward_hook(mk_hook(i)) for i, blk in enumerate(model.transformer.h)]
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in batches:
            o = model(b, labels=b)
            tot += o.loss.item() * b.numel()
            n += b.numel()
    for h in hs:
        h.remove()
    scales = [c for c in collect]
    return tot / n, scales


base_loss, acts = run()
vals = torch.cat(acts)
q_weak = vals.abs().quantile(0.75)          # 删掉最小的 75%
q_strong = vals.abs().quantile(1 - 0.032)   # 删掉最大的 3.2%

lost_weak, _ = run(q_weak, "weak")
lost_strong, _ = run(q_strong, "strong")

m_del_weak = (vals.abs() < q_weak).sum().item() / vals.numel()
m_del_strong = (vals.abs() > q_strong).sum().item() / vals.numel()
mass_weak = vals.abs()[vals.abs() < q_weak].sum().item()
mass_strong = vals.abs()[vals.abs() > q_strong].sum().item()

res = {
    "model": CKPT,
    "activations": int(vals.numel()),
    "base_loss": round(base_loss, 4),
    "delete_weakest": {
        "fraction": round(m_del_weak, 3),
        "activation_mass": round(mass_weak, 1),
        "loss": round(lost_weak, 4),
        "delta": round(lost_weak - base_loss, 4),
    },
    "delete_strongest": {
        "fraction": round(m_del_strong, 3),
        "activation_mass": round(mass_strong, 1),
        "loss": round(lost_strong, 4),
        "delta": round(lost_strong - base_loss, 4),
    },
}
print(json.dumps(res, indent=2))
with open("evidence/ablation_neurons.json", "w") as f:
    json.dump(res, f, indent=2)
