"""文档级注意力隔离的对抗性验证：掩码结构、跨文档不变性、真实数据边界、算力开销。

判据（全部通过才允许用 --doc_mask 训练）：
1) 掩码为「同文档 & 因果」子集，无一条跨文档可见；对角线全可见。
2) 改动文档 A 的 token，文档 B 位置的 logits 必须逐位不变（掩码开）；掩码关时必须变（证明缺陷真实存在）。
3) 真实 TinyStories 块：doc id 只在 <eos> 后一位递增，每个块内文档数 = eos 数 + 1。
4) 关闭 dropout 时前向可复现、loss 有限。
5) 掩码路径相对 is_causal 快路径的算力开销可接受。
"""
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from train import GPT, BinLoader, doc_isolation_mask

torch.set_num_threads(4)
OK = True


def check(name, cond, extra=""):
    global OK
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        OK = False


print("=== 1. 掩码结构 ===")
doc_ids = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2]])
m = doc_isolation_mask(doc_ids)
T = doc_ids.shape[1]
causal = torch.ones(T, T, dtype=torch.bool).tril()
same = doc_ids[0][:, None] == doc_ids[0][None, :]
check("等于 同文档&因果", torch.equal(m[0], same & causal))
check("对角线全可见", bool(m[0].diagonal().all()))
cross = [(i, j) for i in range(T) for j in range(T)
         if doc_ids[0][i] != doc_ids[0][j] and m[0][i, j]]
check("无跨文档可见元素", len(cross) == 0, f"(违例 {len(cross)} 个)")
check("每个位置至少能看到自己", bool(m[0].any(dim=1).all()))
# eos 归属：文档最后一 token 的行应能看到整篇
row3 = m[0, 2]  # doc0 最后一位
check("文档末位可见本篇全部", bool(row3[:3].all()) and not bool(row3[3:].any()))

print("\n=== 2. 跨文档不变性（对抗测试）===")
torch.manual_seed(0)
model = GPT(2048, 128, 4, 4, 256, 0.0)
model.eval()
x = torch.randint(3, 2000, (1, 128))
boundary = 64
d_ids = torch.zeros(1, 128, dtype=torch.long)
d_ids[:, boundary:] = 1          # 前 64 是文档 A，后面是文档 B

with torch.no_grad():
    logit_base_masked, _ = model(x, None, d_ids)
    logit_base_open, _ = model(x, None, None)
    x2 = x.clone()
    x2[:, 8:60] = torch.randint(3, 2000, (1, 52))   # 只改文档 A 中前段
    logit_new_masked, _ = model(x2, None, d_ids)
    logit_new_open, _ = model(x2, None, None)

d_masked = (logit_base_masked[:, boundary:] - logit_new_masked[:, boundary:]).abs().max().item()
d_open = (logit_base_open[:, boundary:] - logit_new_open[:, boundary:]).abs().max().item()
check("掩码开：文档 B logits 完全不受 A 影响", d_masked == 0.0, f"(max|Δ|={d_masked:.3e})")
check("掩码关：A 确实污染 B（缺陷真实）", d_open > 1e-3, f"(max|Δ|={d_open:.3e})")
# 同文档内仍正常：改 A 必须影响 A 自己的后续位置
d_self = (logit_base_masked[:, 60:64] - logit_new_masked[:, 60:64]).abs().max().item()
check("文档内因果注意力仍工作", d_self > 1e-3, f"(max|Δ|={d_self:.3e})")
# 文档 B 自身改动仍会影响自己（未过度屏蔽）
x3 = x.clone()
x3[:, 70:120] = torch.randint(3, 2000, (1, 50))
with torch.no_grad():
    l3, _ = model(x3, None, d_ids)
d_b_self = (logit_base_masked[:, 120:] - l3[:, 120:]).abs().max().item()
check("B 内部因果未被误屏蔽", d_b_self > 1e-3, f"(max|Δ|={d_b_self:.3e})")

print("\n=== 3. 真实 TinyStories 块 ===")
tp = os.path.join(BASE, "data_tiny_eos", "train.bin")
vl = os.path.join(BASE, "data_tiny_eos", "val.bin")
loader = BinLoader(tp, 256, 16, seed=11, eos_id=2)
xr, yr, dr = loader.get()
n_eos = int((xr == 2).sum())
docs_per_row = dr.max(dim=1).values + 1          # 每行相对 doc id 从 0 起
check("每块文档数 = eos 数 + 1", int(docs_per_row.sum()) == xr.shape[0] + n_eos,
      f"(文档 {int(docs_per_row.sum())} / 期望 {xr.shape[0] + n_eos})")
check("每行文档数 = 该行 eos 数 + 1",
      bool(torch.equal(docs_per_row, (xr == 2).sum(dim=1) + 1)))
# 递增只发生在 eos 的下一位
bad = 0
for b in range(xr.shape[0]):
    inc = (dr[b, 1:] != dr[b, :-1]).nonzero().flatten()
    for p in inc:
        if int(xr[b, p]) != 2:
            bad += 1
check("doc id 只在 <eos> 之后递增", bad == 0, f"(违例 {bad})")
# 真实块上也验证不变性
with torch.no_grad():
    L0, _ = model(xr[:1], None, dr[:1])
    xp = xr[:1].clone()
    xp[0, :40] = 500
    L1, _ = model(xp, None, dr[:1])
last = dr[0].max().item()
first_idx = int((dr[0] == last).nonzero()[0])
if first_idx > 0:
    dd = (L0[0, first_idx:] - L1[0, first_idx:]).abs().max().item()
    check("真实块：末篇不受前面篇章影响", dd == 0.0, f"(max|Δ|={dd:.3e}, 末篇起 {first_idx})")
print(f"  块内平均文档边界 {(xr == 2).float().sum().item() / xr.shape[0]:.2f} 个（修复对象正是这些边界）")

print("\n=== 4. 前向可复现 / loss 有限 ===")
model.train()
with torch.no_grad():
    a, la = model(xr, yr, dr)
b, lb = model(xr, yr, dr)
check("两次前向 logits 一致（无 dropout）", torch.equal(a, b))
check("loss 有限", bool(torch.isfinite(lb)))
loss_open = F.cross_entropy(*[model(xr, None, None)[0].view(-1, 2048), yr.view(-1)])
check("掩码版 loss 与无掩码不同（确实换了条件分布）", abs(lb.item() - loss_open.item()) > 1e-4,
      f"({lb.item():.4f} vs {loss_open.item():.4f})")
lb.backward()
gnorm = sum(float(p.grad.norm()) for p in model.parameters() if p.grad is not None)
check("梯度非零", gnorm > 0, f"(Σ‖g‖={gnorm:.2f})")
model.zero_grad(set_to_none=True)


def bench(masked, n=12):
    model.train()
    t = time.time()
    for _ in range(n):
        model.zero_grad(set_to_none=True)
        _, l = model(xr, yr, dr if masked else None)
        l.backward()
    return (time.time() - t) / n


print("\n=== 5. 算力开销 ===")
t_open = bench(False)
t_mask = bench(True)
check("开销 < 60%", t_mask / t_open < 1.6, f"(无掩码 {t_open*1000:.0f} ms/步, 掩码 {t_mask*1000:.0f} ms/步, +{(t_mask/t_open-1)*100:.0f}%)")

print("\n" + ("DOC_MASK_TEST_OK" if OK else "DOC_MASK_TEST_FAILED"))
sys.exit(0 if OK else 1)
