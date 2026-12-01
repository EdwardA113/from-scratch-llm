"""Day 5 验收：从模型自回归采样，写出完整童话。

loss 低不等于会写故事。这个脚本按固定 prompt + 固定 seed 生成，
把 token id 解码回英文，肉眼检查语法、因果链、结尾。
"""
import argparse
import os
import sys

import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--data_dir", default="data_tiny")
    ap.add_argument("--n", type=int, default=260)
    ap.add_argument("--temp", type=float, default=0.75)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tk = Tokenizer.from_file(os.path.join(BASE, args.data_dir, "tokenizer.json"))
    model = GPT2LMHeadModel.from_pretrained(os.path.join(BASE, "models", args.tag))
    model.eval()

    prompts = [
        "Once upon a time, there was a little girl named Lily.",
        "One day, a small dog found a shiny red ball.",
        "Tom was sad because he could not find his toy.",
    ]
    for p in prompts:
        ids = torch.tensor([tk.encode(p).ids])
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=args.n, do_sample=True,
                                 temperature=args.temp, top_k=args.topk,
                                 repetition_penalty=1.15,
                                 pad_token_id=tk.token_to_id("<pad>") or 0)
        text = tk.decode(out[0].tolist())
        print("=" * 70)
        print(f"PROMPT: {p}")
        print("-" * 70)
        print(text)
    print("=" * 70)


if __name__ == "__main__":
    sys.exit(main())
