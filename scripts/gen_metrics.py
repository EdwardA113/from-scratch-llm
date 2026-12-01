"""量化生成质量：停笔行为 + 重复率。

loss/bpc 无法反映"会不会停笔"和"会不会车轱辘话"。对每个模型用同一组
prompt、同一随机流生成多条，用三个可复算指标衡量：

  1. rep4      = 1 - 唯一4gram/总4gram（越高越在复读）
  2. restarts  = 每条平均重开几次故事（"once upon a time" 再出现 = 没停笔）
  3. stop      = 主动吐 <eos> 的样本比例（只有带 EOS 训过的模型才可能 >0）

样本少于 ~30 条时方差很大，别用单 seed / 单 prompt 下结论。
"""
import argparse
import json
import os
import re
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(2)

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "One day, a small dog found a shiny red ball.",
    "Tom was sad because he could not find his toy.",
    "Once upon a time, a boy named Sam lived in a small house.",
    "The little cat wanted to play with the big dog.",
    "A girl found a magic box in the garden.",
    "Ben did not want to share his cake with his sister.",
    "One morning, a bird fell out of its nest.",
    "The old man gave the child a small red apple.",
    "Sara was afraid of the dark, but her mother showed her the stars.",
]


def grams(words, n=4):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def gen(model, tk, prompt, n, temp, eos_id, native=False):
    ids = torch.tensor([tk.encode(prompt).ids])
    if native:
        return gen_native(model, tk, ids, n, temp, eos_id)
    kw = dict(max_new_tokens=n, do_sample=True, temperature=temp, top_k=50,
              repetition_penalty=1.15)
    if eos_id is not None:
        # 有 EOS 词表的模型才允许提前停；否则必然写满 max_new_tokens
        kw["eos_token_id"] = eos_id
        kw["pad_token_id"] = eos_id
    with torch.no_grad():
        out = model.generate(ids, **kw)
    toks = out[0].tolist()
    return tk.decode(toks), (eos_id in toks[len(ids[0]):]) if eos_id is not None else False


@torch.no_grad()
def gen_native(model, tk, ids, n, temp, eos_id, top_k=50, rep_penalty=1.15):
    """modern 架构无 HF generate 可用，手卷采样循环，语义对齐 HF：
    repetition_penalty（对全文已见 token：正 logits 除、负 logits 乘）→ temperature → top_k → softmax 采样。"""
    out = ids
    stopped = False
    for _ in range(n):
        logits, _ = model(out[:, -model.block:])
        logits = logits[:, -1, :].clone()
        if rep_penalty != 1.0:
            seen = torch.unique(out)
            pos = logits[:, seen] > 0
            logits[:, seen] = torch.where(pos, logits[:, seen] / rep_penalty,
                                          logits[:, seen] * rep_penalty)
        logits = logits / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        out = torch.cat([out, nxt], dim=1)
        if eos_id is not None and nxt.item() == eos_id:
            stopped = True
            break
    return tk.decode(out[0].tolist()), stopped


def score(text, hit_eos):
    words = re.findall(r"[A-Za-z']+", text.lower())
    g4 = grams(words)
    rep = 1 - len(set(g4)) / len(g4) if g4 else 0.0
    restarts = max(text.lower().count("once upon a time") - 1, 0)
    return {"rep4": rep, "restarts": restarts, "eos": hit_eos, "words": len(words)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--data_dir", default="data_tiny")
    ap.add_argument("--n", type=int, default=220, help="每条最多生成多少 token")
    ap.add_argument("--samples", type=int, default=3, help="每个 prompt 采样几次")
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    tk = Tokenizer.from_file(os.path.join(BASE, args.data_dir, "tokenizer.json"))
    with open(os.path.join(BASE, args.data_dir, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    eos_id = vocab.get("eos_id") if vocab.get("eos") else None

    total = len(PROMPTS) * args.samples
    print(f"每个模型 {len(PROMPTS)} prompt x {args.samples} 采样 = {total} 条；"
          f"eos_id={eos_id if eos_id is not None else '无 EOS 词表'}\n")
    print(f"{'model':8} {'rep4':>7} {'restarts':>9} {'stop%':>7} {'avg_words':>10}")

    rows = {}
    for tag in args.tags:
        torch.manual_seed(args.seed)          # 每个模型同一随机流，差异只来自权重
        mdl_dir = os.path.join(BASE, "models", tag)
        native = False
        ckpt_p = os.path.join(mdl_dir, "ckpt.pt")
        if os.path.exists(ckpt_p):
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            c = ck["config"]
            if c.get("arch") == "modern":
                from model_modern import ModernGPT
                model = ModernGPT(c["vocab_size"], c["n_embd"], c["n_layer"], c["n_head"],
                                  c["n_positions"], 0.0,
                                  kv_heads=c.get("kv_heads"), mlp_h=c.get("mlp_h"))
                model.load_state_dict(ck["model"])
                model.eval()
                native = True
        if not native:
            model = GPT2LMHeadModel.from_pretrained(mdl_dir)
        model.eval()
        rs = [score(*gen(model, tk, p, args.n, args.temp, eos_id, native=native))
              for p in PROMPTS for _ in range(args.samples)]
        rep = sum(r["rep4"] for r in rs) / len(rs)
        rst = sum(r["restarts"] for r in rs) / len(rs)
        stop = sum(1 for r in rs if r["eos"]) / len(rs)
        wm = sum(r["words"] for r in rs) / len(rs)
        rows[tag] = {"rep4": round(rep, 3), "restarts_per_sample": round(rst, 2),
                     "stop_rate": round(stop, 3), "avg_words": round(wm, 1),
                     "samples": len(rs)}
        print(f"{tag:8} {rep:7.3f} {rst:9.2f} {stop:6.0%} {wm:10.1f}")

    print("\n" + json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
