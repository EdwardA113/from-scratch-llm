"""CPU 训练吞吐实测 v2 —— 逐配置跑，避免单次超时。用法: python bench2.py D C B A"""
import gc
import sys
import time
import torch
import torch.nn as nn

torch.set_num_threads(4)
torch.manual_seed(0)


class TinyGPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, block):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_head, dim_feedforward=4 * d,
            batch_first=True, activation="gelu", norm_first=True,
            dropout=0.0, bias=False,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.register_buffer("mask", torch.triu(torch.full((block, block), float("-inf")), diagonal=1))

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        x = self.blocks(x, mask=self.mask[:T, :T], is_causal=True)
        return self.head(self.ln_f(x))


CONFIGS = {
    "A": ("书里原版 GPT-2 small", 50257, 768, 12, 12, 256, 2, 2),
    "B": ("中型缩水", 50257, 256, 6, 8, 256, 4, 3),
    "C": ("超小 BPE", 32768, 128, 4, 4, 256, 8, 3),
    "D": ("超小 char 级", 65, 128, 4, 4, 256, 16, 5),
    "E": ("小 BPE 4096", 4096, 128, 4, 4, 256, 16, 5),
}

WIKITEXT2 = 2_450_000

for key in sys.argv[1:]:
    name, vocab, d, L, H, block, bs, steps = CONFIGS[key]
    model = TinyGPT(vocab, d, L, H, block)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    data = torch.randint(0, vocab, (bs, block + 1))
    x, y = data[:, :-1], data[:, 1:]

    def step():
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.item()

    step()  # warmup
    t0 = time.perf_counter()
    for _ in range(steps):
        loss_v = step()
    dt = (time.perf_counter() - t0) / steps
    tok_s = bs * block / dt
    ep_s = WIKITEXT2 / tok_s
    print(f"{key} {name:<22} {n_param/1e6:>7.2f}M  步长{dt*1000:>7.0f}ms  "
          f"{tok_s:>7.0f} tok/s  1epoch={ep_s/60:>6.1f}min  10epoch={ep_s*10/3600:>5.2f}h  loss={loss_v:.3f}",
          flush=True)
    del model, opt, data, x, y
    gc.collect()
