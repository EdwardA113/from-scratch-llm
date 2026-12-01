"""Git Re-Basin 复测：P0-a vs P0-b（同语料、不同 seed 独立训练）跨 seed 排列对齐。

文献预期（Entezari 2110.06296 / Ainsworth 2209.04836）：考虑隐单元排列对称性后，
独立 SGD 解之间应近似零屏障线性连通。P1（朴素 SLERP）崩坏至 ppl 47.27，
本脚本检验：若先做激活匹配排列对齐（activation matching + Hungarian），
线性插值屏障是否消失。

方法：
1. P_res  ：对 wte+wpe 输出激活做匹配（残差流全局排列，128 维）
2. 逐层   ：注意力头排列（4 头，对 c_proj 输入按头分块匹配）→ MLP 隐层排列
            （512 维，对 GELU 输出匹配）。先应用残差/头排列再解下游，贪心逐层推进。
3. 自检   ：π(P0-b) 的 val loss 必须逐位等于 P0-b（排列不改写函数）。
4. 屏障   ：α∈[0,1] 线性插值，朴素 vs 对齐，val CE。
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transformers import GPT2LMHeadModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
torch.set_num_threads(2)  # 别抢 TS-i 的核

D = 128
H = 4
HD = 32
L = 4
M = 512


def load_model(name):
    m = GPT2LMHeadModel.from_pretrained(os.path.join(BASE, "models", name))
    m.eval()
    return m


val = np.memmap(os.path.join(BASE, "data", "val.bin"), dtype=np.uint16, mode="r")
rng = np.random.default_rng(42)
starts = rng.integers(0, len(val) - 257, size=64)
batch = np.stack([val[s:s + 257] for s in starts]).astype(np.int64)
tokens = torch.from_numpy(batch)


def capture(model, sites):
    """在指定模块上登记 hook，返回 {site: (N_tokens, dim) 激活}。"""
    buf = {}
    hooks = []

    def mk(name):
        def fn(mod, inp, out):
            x = inp[0] if isinstance(inp, tuple) and len(inp) else out
            buf[name] = x.detach().reshape(-1, x.shape[-1]).float()
        return fn

    for name, mod in sites.items():
        hooks.append(mod.register_forward_hook(mk(name)))
    with torch.no_grad():
        model(tokens[:, :-1])
    for h in hooks:
        h.remove()
    return buf


def solve_perm(xa, xb):
    """最大化 a 第 i 维与 b 第 j 维的激活相关 → P：b_perm[..., i] = b[..., P[i]]。"""
    xa = xa - xa.mean(0, keepdim=True)
    xb = xb - xb.mean(0, keepdim=True)
    sa = xa.norm(dim=0, keepdim=True).clamp_min(1e-8)
    sb = xb.norm(dim=0, keepdim=True).clamp_min(1e-8)
    corr = (xa.T @ xb) / (sa.T * sb)
    corr = torch.nan_to_num(corr, nan=0.0).numpy()
    row, col = linear_sum_assignment(-corr)
    P = np.zeros(len(row), dtype=np.int64)
    P[row] = col
    return P


def apply_res_perm(m, P):
    t = m.transformer
    P = torch.from_numpy(P)
    with torch.no_grad():
        t.wte.weight.data = t.wte.weight.data[:, P]
        t.wpe.weight.data = t.wpe.weight.data[:, P]
        for blk in t.h:
            blk.ln_1.weight.data = blk.ln_1.weight.data[P]
            blk.ln_1.bias.data = blk.ln_1.bias.data[P]
            blk.attn.c_attn.weight.data = blk.attn.c_attn.weight.data[P, :]
            blk.attn.c_proj.weight.data = blk.attn.c_proj.weight.data[:, P]
            blk.attn.c_proj.bias.data = blk.attn.c_proj.bias.data[P]
            blk.ln_2.weight.data = blk.ln_2.weight.data[P]
            blk.ln_2.bias.data = blk.ln_2.bias.data[P]
            blk.mlp.c_fc.weight.data = blk.mlp.c_fc.weight.data[P, :]
            blk.mlp.c_proj.weight.data = blk.mlp.c_proj.weight.data[:, P]
            blk.mlp.c_proj.bias.data = blk.mlp.c_proj.bias.data[P]
        t.ln_f.weight.data = t.ln_f.weight.data[P]
        t.ln_f.bias.data = t.ln_f.bias.data[P]
        m.lm_head.weight.data = m.lm_head.weight.data[:, P]


def apply_head_perm(m, layer, Ph):
    blk = m.transformer.h[layer]
    Ph = torch.from_numpy(Ph)
    idx = torch.arange(D).reshape(H, HD)[Ph].reshape(-1)  # 新次序 ← 旧头
    with torch.no_grad():
        w = blk.attn.c_attn.weight.data  # (D, 3D)
        b_ = blk.attn.c_attn.bias.data
        for seg in range(3):
            lo = seg * D
            w[:, lo:lo + D] = w[:, lo:lo + D][:, idx]
            b_[lo:lo + D] = b_[lo:lo + D][idx]
        blk.attn.c_proj.weight.data = blk.attn.c_proj.weight.data[idx, :]


def apply_mlp_perm(m, layer, Pm):
    blk = m.transformer.h[layer]
    Pm = torch.from_numpy(Pm)
    with torch.no_grad():
        blk.mlp.c_fc.weight.data = blk.mlp.c_fc.weight.data[:, Pm]
        blk.mlp.c_fc.bias.data = blk.mlp.c_fc.bias.data[Pm]
        blk.mlp.c_proj.weight.data = blk.mlp.c_proj.weight.data[Pm, :]


def head_acts(model, layer):
    """c_proj 输入（头拼接输出）按头分块 → (N, H, HD)。"""
    buf = capture(model, {f"h{layer}": model.transformer.h[layer].attn.c_proj})
    return buf[f"h{layer}"].reshape(-1, H, HD)


def val_loss(model, n_batch=32, seed=42):
    r = np.random.default_rng(seed)
    st = r.integers(0, len(val) - 257, size=n_batch)
    x = torch.from_numpy(np.stack([val[s:s + 257] for s in st]).astype(np.int64))
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, n_batch, 8):
            inp = x[i:i + 8]
            logits = model(inp[:, :-1]).logits  # 手动 shift；labels= 会被 HF 再移一位
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), inp[:, 1:].reshape(-1))
            tot += loss.item() * inp.shape[0] * (inp.shape[1] - 1)
            cnt += inp.shape[0] * (inp.shape[1] - 1)
    return tot / cnt


def interp(a, b, alpha):
    m = load_model("P0-a")
    sa = a.state_dict()
    sb = b.state_dict()
    sm = m.state_dict()
    with torch.no_grad():
        for k in sm:
            sm[k].copy_(alpha * sa[k] + (1 - alpha) * sb[k])
    return m


def main():
    a = load_model("P0-a")
    b = load_model("P0-b")

    la, lb = val_loss(a), val_loss(b)
    print(f"P0-a val {la:.4f}  P0-b val {lb:.4f}", flush=True)

    # 1) 残差流全局排列：wte+wpe 输出（= drop 的输入）匹配
    xa = capture(a, {"e": a.transformer.drop})["e"]
    xb = capture(b, {"e": b.transformer.drop})["e"]
    P_res = solve_perm(xa, xb)
    apply_res_perm(b, P_res)
    l1 = val_loss(b)
    print(f"应用残差排列后 P0-b val {l1:.4f}（应与 {lb:.4f} 一致）", flush=True)
    assert abs(l1 - lb) < 1e-4, "残差排列破坏了函数，实现有误"

    # 2) 逐层：头排列 → MLP 隐层排列
    for l in range(L):
        xa = head_acts(a, l)
        xb = head_acts(b, l)
        ca = xa.reshape(-1, H, HD).permute(1, 0, 2).reshape(H, -1)  # (H, N*HD)
        cb = xb.reshape(-1, H, HD).permute(1, 0, 2).reshape(H, -1)
        ca = ca - ca.mean(1, keepdim=True)
        cb = cb - cb.mean(1, keepdim=True)
        corr = (ca @ cb.T) / (ca.norm(dim=1, keepdim=True) * cb.norm(dim=1, keepdim=True).T).clamp_min(1e-8)
        corr = torch.nan_to_num(corr, nan=0.0).numpy()
        row, col = linear_sum_assignment(-corr)
        Ph = np.zeros(H, dtype=np.int64)
        Ph[row] = col
        apply_head_perm(b, l, Ph)

        xa = capture(a, {f"m{l}": a.transformer.h[l].mlp.act})[f"m{l}"]
        xb = capture(b, {f"m{l}": b.transformer.h[l].mlp.act})[f"m{l}"]
        Pm = solve_perm(xa, xb)
        apply_mlp_perm(b, l, Pm)

    l2 = val_loss(b)
    print(f"全部排列后 P0-b val {l2:.4f}（应与 {lb:.4f} 一致）", flush=True)
    assert abs(l2 - lb) < 1e-4, "层内排列破坏了函数，实现有误"

    # 3) 屏障对比：朴素 vs 对齐
    alphas = [round(0.1 * i, 1) for i in range(11)]
    naive, aligned = [], []
    for al in alphas:
        m1 = interp(a, load_model("P0-b"), al)
        naive.append(val_loss(m1))
        del m1
        m2 = interp(a, b, al)
        aligned.append(val_loss(m2))
        del m2
        print(f"α={al:.1f}  naive {naive[-1]:.4f}  aligned {aligned[-1]:.4f}", flush=True)

    endpt = max(la, lb)
    res = {
        "pair": "P0-a × P0-b（同语料 A 段，seed 1 vs 2，独立初始化）",
        "val_loss": {"P0-a": la, "P0-b": lb, "P0-b_aligned": l2},
        "alphas": alphas,
        "naive": naive,
        "aligned": aligned,
        "naive_barrier": max(naive) - endpt,
        "aligned_barrier": max(aligned) - endpt,
        "note": "屏障 = 插值曲线最高点 − 两端点较大值；≈0 即线性连通（Re-Basin 预期）",
    }
    out = os.path.join(BASE, "evidence", "rebasin_p0.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\nnaive 屏障 {res['naive_barrier']:.4f} → aligned 屏障 {res['aligned_barrier']:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
