"""unigram baseline —— 只看 token 频率、完全不看上下文。

回答的问题：这个模型的成绩，比"背统计频率"强多少？
Eric Mey 的 Day 5 用同一套逻辑做 scoreboard：训练 token 频率 +1 平滑，
在同一个验证集上算 NLL，要求 trained <= 0.70 * unigram。

若不满足，说明模型学到的基本只是词频，不是上下文结构。
"""
import argparse
import json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_bin", nargs="+", default=["data/train_b.bin"])
    ap.add_argument("--val_bin", default="data/val.bin")
    ap.add_argument("--vocab", type=int, default=129)
    ap.add_argument("--cpt", type=float, default=None,
                    help="chars per token，给了就另算 bits/char")
    ap.add_argument("--model_loss", type=float, default=None,
                    help="待比较的模型 val loss")
    args = ap.parse_args()

    tr = np.concatenate([np.fromfile(p, dtype=np.uint16) for p in args.train_bin])
    va = np.fromfile(args.val_bin, dtype=np.uint16)

    counts = np.bincount(tr, minlength=args.vocab) + 1.0   # +1 平滑
    p = counts / counts.sum()

    # 语言模型预测的是"下一个 token"，第一个 token 没有前文，跳过
    targets = va[1:]
    nll = -np.log(p[targets])

    uni_loss = float(nll.mean())
    uni_ppl = float(np.exp(uni_loss))
    uniform_loss = float(np.log(args.vocab))

    out = {
        "train_tokens": int(tr.size),
        "val_targets": int(targets.size),
        "vocab": args.vocab,
        "uniform_loss(ln V)": round(uniform_loss, 4),
        "unigram_loss": round(uni_loss, 4),
        "unigram_ppl": round(uni_ppl, 2),
    }
    if args.cpt:
        out["unigram_bits_per_char"] = round(uni_loss / np.log(2) / args.cpt, 3)
    if args.model_loss is not None:
        ratio = args.model_loss / uni_loss
        out["model_loss"] = args.model_loss
        out["model/unigram"] = round(ratio, 3)
        out["rule_0.70"] = "pass" if ratio <= 0.70 else "FAIL（模型没比词频强多少）"
        if args.cpt:
            out["model_bits_per_char"] = round(args.model_loss / np.log(2) / args.cpt, 3)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
