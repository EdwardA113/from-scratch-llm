"""把 val loss 拆成\"预测普通 token\"和\"预测 <eos>\"两部分。

TS-c 的 val_loss 比 TS-a 高，直接对比不公平：EOS 在语料里只占 0.4%，
但它是句子结束处的强不确定性事件，单独就能抬高整体均值。
拆开看，才能判断模型对正文的建模到底有没有退步。
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--data_dir", default="data_tiny_eos")
    ap.add_argument("--blocks", type=int, default=60)
    ap.add_argument("--block", type=int, default=256)
    args = ap.parse_args()

    dd = os.path.join(BASE, args.data_dir)
    vocab = json.load(open(os.path.join(dd, "vocab.json"), encoding="utf-8"))
    eos_id = vocab.get("eos_id")
    if eos_id is None:
        raise SystemExit("该词表没有 <eos>，无需分解")

    data = np.fromfile(os.path.join(dd, "val.bin"), dtype=np.uint16).astype(np.int64)
    model = GPT2LMHeadModel.from_pretrained(os.path.join(BASE, "models", args.tag))
    model.eval()

    tot_loss, tot_n = 0.0, 0
    eos_loss, eos_n = 0.0, 0
    oth_loss, oth_n = 0.0, 0

    with torch.no_grad():
        for b in range(args.blocks):
            s = b * args.block
            # 输入不能超过 n_positions(256)，否则位置嵌入越界；用 256 token 预测其 255 个
            x = torch.from_numpy(data[s:s + args.block]).unsqueeze(0)
            if x.size(1) < args.block:
                break
            logits = model(x).logits[0].float()          # (T+1, V)
            tgt = x[0, 1:]                                # 预测下一个 token
            lg = logits[:-1]                              # 对齐
            l = F.cross_entropy(lg, tgt, reduction="none")
            tot_loss += float(l.sum()); tot_n += l.numel()
            is_eos = tgt == eos_id
            el = l[is_eos]
            eos_loss += float(el.sum()); eos_n += int(is_eos.sum())
            oth = l[~is_eos]
            oth_loss += float(oth.sum()); oth_n += oth.numel()

    print(f"[{args.tag}] 共 {tot_n:,} 个预测位置，其中 <eos> {eos_n} 个（{eos_n/tot_n:.2%}）")
    print(f"  整体      loss {tot_loss/tot_n:.4f}")
    print(f"  仅 <eos>  loss {eos_loss/max(eos_n,1):.4f}  (占总量 {eos_loss/tot_loss:.1%})")
    print(f"  仅正文    loss {oth_loss/max(oth_n,1):.4f}")


if __name__ == "__main__":
    main()
