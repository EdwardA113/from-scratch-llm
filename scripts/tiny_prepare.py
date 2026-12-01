"""TinyStories 数据准备：专为小模型设计的合成故事语料（简单词汇 + 完整叙事）。

为什么换数据：WikiText-2 是维基百科的冷门条目，生僻专名和数字占比重，1.87M 参数模型
难以从中学会"正常说话"。TinyStories 的词汇被刻意限制，句子短、因果清楚，
小模型能真正学会连贯表达——数据质量 > 数据量。
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pyarrow.parquet as pq
from tokenizers import ByteLevelBPETokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--n", type=int, default=150_000)
    ap.add_argument("--vocab", type=int, default=2048)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--out", default="data_tiny", help="输出目录（相对项目根）")
    ap.add_argument("--eos", action="store_true",
                    help="每条故事末尾插入 <eos>：没有它模型永远学不会停笔")
    args = ap.parse_args()
    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)

    pf = pq.ParquetFile(args.parquet)
    texts = []
    for batch in pf.iter_batches(batch_size=10_000, columns=["text"]):
        texts.extend(batch["text"].to_pylist())
        if len(texts) >= args.n:
            break
    texts = [t.strip() for t in texts[:args.n] if t and t.strip()]
    print(f"取到 {len(texts):,} 篇故事，总 {sum(len(t) for t in texts)/1e6:.1f}M 字符")

    # 按故事文本（归一化后）的 SHA256 分桶切分，而不是按位置切尾部。
    # 理由：TinyStories 是模板化的，相邻故事常同源换词；按位置切会让验证集
    # 和训练集共享模板，等于让模型考自己做过的题。
    def bucket(t):
        norm = " ".join(t.split()).lower()
        return int(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8], 16) % 100

    pct = max(1, int(round(args.val_frac * 100)))
    train_texts, val_texts = [], []
    for t in texts:
        (val_texts if bucket(t) < pct else train_texts).append(t)
    dup = len(texts) - len({hashlib.sha256(" ".join(t.split()).lower().encode()).hexdigest() for t in texts})
    print(f"train {len(train_texts):,} 篇 / val {len(val_texts):,} 篇"
          f"（hash 分桶 {100-pct}/{pct}，语料内完全重复 {dup:,} 篇）")

    specials = ["<pad>", "<unk>"] + (["<eos>"] if args.eos else [])
    tk = ByteLevelBPETokenizer(add_prefix_space=False)
    tk.train_from_iterator(train_texts[:30_000], vocab_size=args.vocab, min_frequency=2,
                           special_tokens=specials)
    tk.save(os.path.join(out_dir, "tokenizer.json"))
    V = tk.get_vocab_size()
    eos_id = tk.token_to_id("<eos>")
    print(f"BPE 词表 V={V}" + (f"，<eos> id={eos_id}" if args.eos else "（无 <eos>）"))

    def encode_to_file(texts, path, chunk_chars=4_000_000):
        """分块编码：130M 字符一次性喂给 tokenizer 会要求 GB 级连续内存。

        逐条 encode 再补 <eos>，让边界落在故事末尾——拼成一整块再 encode
        就再也找不回每条故事的结束位置了。
        """
        total = 0
        with open(path, "wb") as f:
            buf, n = [], 0

            def flush(b):
                nonlocal total
                pieces = []
                for enc in tk.encode_batch(b):
                    pieces.append(np.asarray(enc.ids, dtype=np.uint16))
                    if args.eos:
                        pieces.append(np.asarray([eos_id], dtype=np.uint16))
                ids = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint16)
                f.write(ids.tobytes())
                total += ids.size

            for t in texts:
                buf.append(t)
                n += len(t) + 2
                if n >= chunk_chars:
                    flush(buf)
                    buf, n = [], 0
            if buf:
                flush(buf)
        return total

    for name, sub in (("train.bin", train_texts), ("val.bin", val_texts)):
        n_tok = encode_to_file(sub, os.path.join(out_dir, name))
        print(f"  {name}: {n_tok:,} tokens", flush=True)

    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_size": V, "type": "bytelevel_bpe", "tokenizer": "tokenizer.json",
                   "eos": bool(args.eos), "eos_id": eos_id}, f)

    # 数据指纹：固化的不是只读权限，是"下次跑之前能发现文件变了"
    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    man = {}
    for name in ("train.bin", "val.bin", "tokenizer.json", "vocab.json"):
        p = os.path.join(out_dir, name)
        man[name] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    man["stories"] = {"train": len(train_texts), "val": len(val_texts)}
    man["split"] = f"sha256-bucket {100-pct}/{pct}"
    man["eos"] = bool(args.eos)
    with open(os.path.join(out_dir, "FROZEN.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    print(f"已写出 {out_dir}（FROZEN.json 记录 4 个文件的指纹）")


if __name__ == "__main__":
    main()
