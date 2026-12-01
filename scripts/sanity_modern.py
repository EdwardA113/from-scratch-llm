# -*- coding: utf-8 -*-
"""TS-h 开训前 sanity：参数量配平核对 + 单 batch 过拟合 + 生成/doc_ids 冒烟。"""
import os
import sys

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_modern import ModernGPT  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)

V, D, L, H, BLOCK = 2048, 128, 4, 4, 256
m = ModernGPT(V, D, L, H, BLOCK, 0.0, kv_heads=2, mlp_h=410)
n_par = m.n_params()
n_sd = sum(v.numel() for v in m.state_dict().values())
print(f"params()={n_par:,}  state_dict={n_sd:,}  (TS-g: 1,088,256 / 1,350,400) "
      f"差 {n_par-1088256:+,} ({(n_par/1088256-1)*100:+.2f}%) / {n_sd-1350400:+,} ({(n_sd/1350400-1)*100:+.2f}%)")
assert abs(n_sd / 1350400 - 1) < 0.002, "state_dict 配平超差 0.2%"

dd = os.path.join(BASE, "data_tiny_eos")
data = np.memmap(os.path.join(dd, "train.bin"), dtype=np.uint16, mode="r")
x = torch.from_numpy(data[: 4 * BLOCK].astype(np.int64).reshape(4, BLOCK))
y = torch.from_numpy(data[1: 4 * BLOCK + 1].astype(np.int64).reshape(4, BLOCK))

opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
m.train()
for i in range(80):
    _, loss = m(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if i in (0, 19, 79):
        print(f"overfit it {i+1:>3} loss {loss.item():.4f}")
assert loss.item() < 1.0, "单 batch 80 步 loss 未降到位"

m.eval()
# doc_ids 路径冒烟（--doc_mask 才会用到，但接口必须不炸）
doc = torch.cumsum((x == 2).long(), dim=1) - (x == 2).long()
with torch.no_grad():
    _, l2 = m(x, y, doc)
print(f"doc_ids 路径 loss {l2.item():.4f}（正常值域即可）")
# 生成冒烟
ids = m.generate(x[:1, :16], max_new=40, temperature=0.8, top_k=50)
print(f"generate 冒烟：{ids.shape} 末 token {ids[0, -1].item()}")
print("SANITY_OK")
