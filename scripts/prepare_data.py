"""从零构筑：char-level 分词与数据准备（WikiText-2 raw）。"""
import json
import os

import numpy as np
from datasets import load_dataset

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

ds = load_dataset(
    "parquet",
    data_files={
        "train": os.path.join(DATA, "wikitext", "wikitext-2-raw-v1", "train-00000-of-00001.parquet"),
        "validation": os.path.join(DATA, "wikitext", "wikitext-2-raw-v1", "validation-00000-of-00001.parquet"),
    },
)

train_text = "\n".join(ds["train"]["text"])
val_text = "\n".join(ds["validation"]["text"])
print(f"原始字符数  train={len(train_text):,}  val={len(val_text):,}")

# 按出现频次建词表：WikiText-2 含大量德语/法语 unicode 杂字，全收会让
# 输出层 B×T×V 爆炸。只保留高频 128 个，其余统一映射到 <unk>。
from collections import Counter
counts = Counter(train_text + val_text)
KEEP = 128
chars = [c for c, _ in counts.most_common(KEEP)]
stoi = {c: i for i, c in enumerate(chars)}
UNK = KEEP
itos = {i: c for c, i in stoi.items()}
itos[UNK] = "<unk>"
V = KEEP + 1
kept_ratio = sum(counts[c] for c in chars) / sum(counts.values())
print(f"字符词表 V={V}（保留高频 {KEEP} + unk，覆盖 {kept_ratio:.2%} 字符出现量）")
print("词表:", "".join(chars[:40]).replace("\n", "\\n"))

# 训练集截断到前 N 字符（本机 CPU 预算内）；切成两段供"同 base 不同数据"的多样性实验
CAP = 6_000_000
train_text = train_text[:CAP]
half = len(train_text) // 2
print(f"训练用字符数 {len(train_text):,}（A 段 {half:,} / B 段 {len(train_text)-half:,}）")


def encode(s):
    return np.array([stoi.get(c, UNK) for c in s], dtype=np.uint16)

train_ids = encode(train_text)
val_ids = encode(val_text)

train_a = train_ids[:half]
train_b = train_ids[half:]
train_a.tofile(os.path.join(DATA, "train_a.bin"))
train_b.tofile(os.path.join(DATA, "train_b.bin"))
val_ids.tofile(os.path.join(DATA, "val.bin"))
with open(os.path.join(DATA, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump({"stoi": stoi, "itos": itos, "vocab_size": V}, f, ensure_ascii=False)

# 数据指纹：以后每次开训前能发现"数据什么时候变了"
import hashlib


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


man = {}
for name in ("train_a.bin", "train_b.bin", "val.bin", "vocab.json"):
    p = os.path.join(DATA, name)
    man[name] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
man["split"] = "positional (WikiText train A/B + official valid split)"
with open(os.path.join(DATA, "FROZEN.json"), "w", encoding="utf-8") as f:
    json.dump(man, f, indent=2)

print(f"已写出 train_a.bin({train_a.size:,}) train_b.bin({train_b.size:,}) "
      f"val.bin({val_ids.size:,}) vocab.json(V={V})  FROZEN.json")
