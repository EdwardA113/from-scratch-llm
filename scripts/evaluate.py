"""三方同卷考核：P0-a（父）、P0-b（母）、P1（融合子代）。

纪律（沿用 little-life）：
  - 同一份 held-out 验证切片、同一随机种子、同一评估流程
  - 不只看 val loss，同时验证权重非空（防止"退出码 0 就算成功"）
  - 生成样例并排展示，人工可判
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from transformers import GPT2LMHeadModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(4)

BLOCK = 256
N_BATCH = 64
PROMPT = "The history of the"


def build_codec(data_dir):
    """返回 (vocab_size, pad_id, encode(str)->ids, decode(ids)->str, kind)。"""
    dd = os.path.join(BASE, data_dir)
    with open(os.path.join(dd, "vocab.json"), encoding="utf-8") as f:
        voc = json.load(f)
    V = voc["vocab_size"]
    if "itos" in voc:  # char 级
        stoi = voc["stoi"]
        itos = {int(k): v for k, v in voc["itos"].items()}

        def enc(s):
            return [stoi.get(c, V - 1) for c in s]

        def dec(ids):
            return "".join(itos.get(int(i), "?") for i in ids)

        return V, V - 1, enc, dec, "char"

    from tokenizers import Tokenizer  # 小 BPE
    tk = Tokenizer.from_file(os.path.join(dd, "tokenizer.json"))
    return V, 0, lambda s: tk.encode(s).ids, lambda ids: tk.decode(list(ids)), "bpe"


def val_loss(model, val, vocab_size, start):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for j in range(N_BATCH):
            i = start + j * BLOCK
            x = torch.from_numpy(val[i:i + BLOCK].astype(np.int64))[None]
            y = torch.from_numpy(val[i + 1:i + 1 + BLOCK].astype(np.int64))[None]
            out = model(x, labels=x)  # HF 内部自行 shift；传 y 会二次错位
            total += out.loss.item()
    return total / N_BATCH


def decode(ids, itos):
    return "".join(itos.get(int(i), "?") for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--cpt", type=float, default=1.0, help="每 token 平均字符数（BPE 用 3.5 左右）")
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()

    V, pad_id, enc, dec, kind = build_codec(args.data_dir)
    val = np.memmap(os.path.join(BASE, args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    start = len(val) - N_BATCH * BLOCK - 1

    rows = []
    for tag in args.tags:
        path = os.path.join(BASE, "models", tag)
        model = GPT2LMHeadModel.from_pretrained(path)
        model.eval()
        n_par = sum(p.numel() for p in model.parameters())
        wsum = sum(float(p.abs().sum()) for p in model.parameters())
        assert wsum > 0.1, f"{tag} 权重疑似全零/未加载"
        vl = val_loss(model, val, V, start)
        ppl = math.exp(min(vl, 20))

        torch.manual_seed(1234)
        ids = torch.tensor([enc(PROMPT)], dtype=torch.long)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=60 if kind == "bpe" else 120,
                                 do_sample=True, top_k=40, temperature=0.8,
                                 pad_token_id=pad_id, eos_token_id=pad_id)
        text = dec(out[0].tolist()).replace("\n", " ")
        bpc = vl / math.log(2) / args.cpt  # nats/token → bits/token → bits/char
        rows.append({"tag": tag, "kind": kind, "params": n_par, "val_loss": round(vl, 4),
                     "ppl": round(ppl, 2), "bits_per_char": round(bpc, 4),
                     "w_abs_sum": round(wsum, 2), "sample": text})
        print(f"{tag:<12} [{kind}] params={n_par:>9,}  val_loss={vl:.4f}  ppl={ppl:>7.2f}  "
              f"bpc={bpc:.3f}  |w|={wsum:.1f}", flush=True)
        print(f"   sample: {text[:250]!r}\n", flush=True)

    out = os.path.join(BASE, "evidence", "exam_p0.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    old = []
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            old = [r for r in json.load(f) if r["tag"] not in args.tags]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(old + rows, f, ensure_ascii=False, indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
