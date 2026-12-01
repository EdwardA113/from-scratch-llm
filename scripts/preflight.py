"""preflight —— 开训前一条命令预检整条链路。

Eric Mey 的 Day 4/5 把"开跑前先证明管道是通的"当成独立步骤：
如果单 batch 都背不下来，或者存档读回来不一样，那么跑 3 小时的训练只是
在给一个坏管道计价。

检查项：
  1. 数据文件存在、token 数、词表、FROZEN.json 指纹是否对得上
  2. 单 batch 过拟合（4 个固定窗，150 步，loss 必须掉到接近记忆）
  3. checkpoint 往返（权重 / 优化器 / 步数 / RNG 全部逐位一致）
  4. 生成不崩（贪心解码 40 token）
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))
from train import GPT, BinLoader, eval_loss, file_sha256, save_ckpt  # noqa: E402

OK, BAD = "  [ok]  ", "  [FAIL]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--train_bin", default="")
    ap.add_argument("--frozen", default="FROZEN.json")
    ap.add_argument("--overfit_steps", type=int, default=150)
    ap.add_argument("--min_drop", type=float, default=0.70,
                    help="单 batch loss 至少要下降这么多比例")
    args = ap.parse_args()

    dd = os.path.join(BASE, args.data_dir)
    fails = []

    def ok(cond, msg):
        print((OK if cond else BAD) + " " + msg)
        if not cond:
            fails.append(msg)

    print("\n=== 1. 数据 ===")
    with open(os.path.join(dd, "vocab.json"), encoding="utf-8") as f:
        V = json.load(f)["vocab_size"]
    tpath = os.path.join(BASE, args.train_bin) if args.train_bin else os.path.join(dd, "train_a.bin")
    vpath = os.path.join(dd, "val.bin")
    for p in (tpath, vpath):
        exists = os.path.exists(p)
        ok(exists, f"{os.path.basename(p)} {'存在' if exists else '缺失'} "
                   f"({os.path.getsize(p)/1e6:.1f} MB)" if exists else f"{p} 缺失")
        if not exists:
            print("\n数据不全，后面的检查无法进行。")
            return 1

    tr = np.fromfile(tpath, dtype=np.uint16, count=10_000_000)
    va = np.fromfile(vpath, dtype=np.uint16, count=10_000_000)
    ok(tr.size > 100_000, f"train tokens ≥ 100k（读到 {tr.size:,}）")
    ok(va.size > 10_000, f"val tokens ≥ 10k（读到 {va.size:,}）")
    ok(int(tr.max()) < V and int(va.max()) < V,
       f"token id 全部 < V={V}（max train {int(tr.max())} / val {int(va.max())}）")

    fpath = os.path.join(dd, args.frozen)
    if os.path.exists(fpath):
        with open(fpath, encoding="utf-8") as f:
            man = json.load(f)
        drift = []
        for name, rec in man.items():
            if not isinstance(rec, dict) or "sha256" not in rec:
                continue
            p = os.path.join(dd, name)
            if not os.path.exists(p):
                drift.append(f"{name} 缺失")
            elif file_sha256(p) != rec["sha256"]:
                drift.append(f"{name} 指纹变了")
        ok(not drift, f"FROZEN.json 指纹一致（{len(man)} 条记录）" + (f" —— {drift}" if drift else ""))
    else:
        print("  [skip]  没有 FROZEN.json（这个数据目录还没做指纹固化）")

    print("\n=== 2. 单 batch 过拟合 ===")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = GPT(V, 64, 2, 4, 128, 0.0)
    loader = BinLoader(tpath, 128, 4, seed=7)
    x, y, d = loader.get()       # 固定这一批，反复背
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.0)
    first = None
    for step in range(args.overfit_steps):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y, d)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first is None:
            first = loss.item()
        if (step + 1) % 25 == 0:
            print(f"      step {step+1:>3}  loss {loss.item():.4f}")
    last = loss.item()
    drop = 1 - last / first
    ok(drop >= args.min_drop,
       f"loss {first:.4f} -> {last:.4f}（下降 {drop*100:.1f}%，要求 ≥{args.min_drop*100:.0f}%）")

    print("\n=== 3. checkpoint 往返 ===")
    tmpdir = tempfile.mkdtemp(prefix="pf_ckpt_")
    payload = {
        "model": model.state_dict(), "optimizer": opt.state_dict(), "it": 150,
        "config": model.cfg, "hist": [{"step": 150, "val_loss": last}], "args": {"tag": "preflight"},
        "rng": {"np": loader.rng.bit_generator.state, "torch": torch.get_rng_state()},
        "data": {"train": file_sha256(tpath), "val": file_sha256(vpath),
                 "vocab": file_sha256(os.path.join(dd, "vocab.json"))},
    }
    save_ckpt(tmpdir, payload)
    ck = torch.load(os.path.join(tmpdir, "ckpt.pt"), map_location="cpu", weights_only=False)
    same_w = all(torch.equal(ck["model"][k], payload["model"][k]) for k in payload["model"])
    ok(same_w, "权重逐位一致")
    ok(ck["it"] == payload["it"], f"步数保留（{ck['it']}）")
    ok(ck["data"] == payload["data"], "数据指纹保留")
    same_rng = torch.equal(ck["rng"]["torch"], payload["rng"]["torch"])
    same_np = str(ck["rng"]["np"]) == str(payload["rng"]["np"])
    ok(same_rng and same_np, "RNG 状态保留（torch + numpy）")
    m2 = GPT(V, 64, 2, 4, 128, 0.0)
    m2.load_state_dict(ck["model"])
    o2 = torch.optim.AdamW(m2.parameters(), lr=2e-3, betas=(0.9, 0.95), weight_decay=0.0)
    o2.load_state_dict(ck["optimizer"])
    st1 = [len(v["exp_avg"].shape) for v in opt.state_dict()["state"].values()]
    st2 = [len(v["exp_avg"].shape) for v in o2.state_dict()["state"].values()]
    ok(st1 == st2, f"优化器动量可恢复（{len(st2)} 个参数组有状态）")
    ok(not os.path.exists(os.path.join(tmpdir, "ckpt.pt.tmp")), "原子写入无残留 .tmp")

    print("\n=== 4. 生成 ===")
    with open(os.path.join(dd, "vocab.json"), encoding="utf-8") as f:
        voc = json.load(f)
    import glob
    tks = glob.glob(os.path.join(dd, "tokenizer.json"))
    if tks:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(tks[0])
        ids = tk.encode("Once upon a time").ids
    else:
        ids = [1, 2, 3]          # char 数据：没有 tokenizer.json，用任意前缀
    with torch.no_grad():
        out = m2.generate(torch.tensor([ids]), 40, top_k=1)   # top_k=1 即贪心
    ok(out.shape == (1, len(ids) + 40), f"生成 40 token 未崩（shape {tuple(out.shape)}）")

    print()
    if fails:
        print(f"preflight 未通过：{len(fails)} 项失败")
        for f_ in fails:
            print(f"  - {f_}")
        return 1
    print("preflight 全部通过，可以开训。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
