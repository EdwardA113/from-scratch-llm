"""CPU 训练吞吐实测：评估本机能否从零构筑「超小 GPT」。
对应 rasbt/LLMs-from-scratch 的架构（decoder-only, pre-LN, tied embeddings）。
只测 forward+backward+AdamW 的稳态耗时，不涉及数据集。
"""
import time
import torch
import torch.nn as nn

torch.set_num_threads(4)  # i5-10210U: 4 物理核，超线程对 GEMM 无益
torch.manual_seed(0)


class TinyGPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, block):
        super().__init__()
        self.block = block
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
        self.head.weight = self.tok.weight          # tied
        self.register_buffer("mask", torch.triu(torch.full((block, block), float("-inf")), diagonal=1))

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = self.blocks(x, mask=self.mask[:T, :T], is_causal=True)
        return self.head(self.ln_f(x))


CONFIGS = [
    # name, vocab, d_model, layers, heads, block, batch
    ("A. 书里原版 GPT-2 small", 50257, 768, 12, 12, 256, 4),
    ("B. 中型缩水 (~15M)", 50257, 256, 6, 8, 256, 8),
    ("C. 超小 BPE (~4M)", 50257, 128, 4, 4, 256, 16),
    ("D. 超小 char 级 (~0.4M)", 65, 128, 4, 4, 256, 16),
]

WIKITEXT2_TOKENS = 2_450_000  # 约 2.45M tokens（BPE 计）

print(f"{'配置':<24}{'参数量':>10}{'ms/step':>10}{'tok/s':>10}{'1 epoch':>12}{'10 epoch':>12}")
print("-" * 78)

for name, vocab, d, L, H, block, bs in CONFIGS:
    model = TinyGPT(vocab, d, L, H, block)
    n_params = sum(p.numel() for p in model.parameters())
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

    for _ in range(2):  # warmup
        step()
    t0 = time.perf_counter()
    N = 10
    for _ in range(N):
        step()
    dt = (time.perf_counter() - t0) / N
    tok_s = bs * block / dt
    ep = WIKITEXT2_TOKENS / tok_s
    print(f"{name:<24}{n_params/1e6:>9.2f}M{dt*1000:>10.0f}{tok_s:>10.0f}"
          f"{ep/60:>10.1f}分{ep*10/3600:>10.2f}时")
    del model, opt
    import gc; gc.collect()
