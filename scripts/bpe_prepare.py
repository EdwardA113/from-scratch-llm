"""小 BPE（V=4096）数据准备：词表比 char 级大但远小于 GPT-2 的 50257。

教训沿用：CPU 上输出层 B×T×V 是主成本，V=4096 仍在可行区（实测 1949 tok/s）。
字节级 BPE 不会产生 OOV，val 集可完整编码。
"""
import json
import os

import numpy as np
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "data", "wikitext", "wikitext-2-raw-v1")
OUT = os.path.join(BASE, "data_bpe")
os.makedirs(OUT, exist_ok=True)

ds = load_dataset("parquet", data_files={
    "train": os.path.join(SRC, "train-00000-of-00001.parquet"),
    "validation": os.path.join(SRC, "validation-00000-of-00001.parquet"),
})
train_text = "\n".join(ds["train"]["text"])[:6_000_000]
val_text = "\n".join(ds["validation"]["text"])
half = len(train_text) // 2
text_a, text_b = train_text[:half], train_text[half:]

VOCAB = 4096
tk = ByteLevelBPETokenizer(add_prefix_space=False)
tk.train_from_iterator([text_a], vocab_size=VOCAB, min_frequency=2,
                       special_tokens=["<pad>", "<unk>"])
tk.save(os.path.join(OUT, "tokenizer.json"))

V = tk.get_vocab_size()
print(f"BPE 词表 V={V}")

def enc(text, name):
    ids = np.array(tk.encode(text).ids, dtype=np.uint16)
    ids.tofile(os.path.join(OUT, name))
    print(f"  {name}: {ids.size:,} tokens  ({len(text):,} chars → {len(text)/ids.size:.2f} chars/token)")
    return ids

a = enc(text_a, "train_a.bin")
b = enc(text_b, "train_b.bin")
v = enc(val_text, "val.bin")

with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump({"vocab_size": V, "type": "bytelevel_bpe", "tokenizer": "tokenizer.json"}, f)
print(f"已写出 {OUT}（V={V}, A={a.size:,}, B={b.size:,}, val={v.size:,}）")
