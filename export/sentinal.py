"""Model Configuration"""

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
 
PAD = 0
VOCAB = 257
LABELS = ["healthy", "failing", "stuck"]
 
 
class Attention(nn.Module):
    def __init__(self, dims, heads):
        super().__init__()
        self.heads = heads
        self.query_proj = nn.Linear(dims, dims, bias=False)
        self.key_proj = nn.Linear(dims, dims, bias=False)
        self.value_proj = nn.Linear(dims, dims, bias=False)
        self.out_proj = nn.Linear(dims, dims, bias=False)
 
    def forward(self, x, mask):
        B, T, D = x.shape
        H = self.heads
        q = self.query_proj(x).view(B, T, H, D // H).transpose(1, 2)
        k = self.key_proj(x).view(B, T, H, D // H).transpose(1, 2)
        v = self.value_proj(x).view(B, T, H, D // H).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D // H) + mask
        o = torch.matmul(torch.softmax(s, dim=-1), v)
        return self.out_proj(o.transpose(1, 2).reshape(B, T, D))
 
 
class Block(nn.Module):
    def __init__(self, dims, heads, mlp):
        super().__init__()
        self.ln1 = nn.LayerNorm(dims, eps=1e-5)
        self.attn = Attention(dims, heads)
        self.ln2 = nn.LayerNorm(dims, eps=1e-5)
        self.ff1 = nn.Linear(dims, mlp)
        self.ff2 = nn.Linear(mlp, dims)
 
    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
 
 
class Sentinal(nn.Module):
    def __init__(self, window=1024, dims=256, heads=4, layers=6, mlp=1024, classes=3, **_):
        super().__init__()
        self.window = window
        self.tok = nn.Embedding(VOCAB, dims)
        self.pos = nn.Embedding(window, dims)
        self.blocks = nn.ModuleList([Block(dims, heads, mlp) for _ in range(layers)])
        self.ln = nn.LayerNorm(dims, eps=1e-5)
        self.feat = nn.Linear(3, dims)
        self.health = nn.Sequential(nn.Linear(dims, dims), nn.GELU(), nn.Linear(dims, classes))
        self.eta = nn.Sequential(nn.Linear(dims, dims), nn.GELU(), nn.Linear(dims, 1))
 
    def forward(self, text, elapsed, span, gap):
        keep = (text != PAD).to(self.tok.weight.dtype)
        h = self.tok(text.long()) + self.pos.weight[None, : text.shape[1]]
        mask = ((1.0 - keep) * -1e9)[:, None, None, :]
        for b in self.blocks:
            h = b(h, mask)
        h = self.ln(h)
        w = keep[..., None]
        pooled = (h * w).sum(1) / torch.clamp(w.sum(1), min=1.0) + h[:, -1]
        feats = torch.stack([torch.log1p(torch.clamp(v, min=0.0)) for v in (elapsed, span, gap)], dim=-1)
        z = pooled + self.feat(feats)
        probs = torch.softmax(self.health(z), dim=-1)
        eta_seconds = torch.clamp(torch.expm1(self.eta(z).squeeze(-1)), min=0.0)
        return probs, eta_seconds
 
    @classmethod
    def from_pretrained(cls, path="."):
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(str(path)))
        cfg = json.loads((path / "config.json").read_text())
        model = cls(**cfg)
        model.load_state_dict(load_file(str(path / "model.safetensors")))
        return model.eval()
 
 
def encode(output, window=1024):
    data = output.encode("utf-8", "replace") if isinstance(output, str) else bytes(output)
    data = data[-window:]
    x = torch.zeros(1, window, dtype=torch.int32)
    if data:
        x[0, window - len(data):] = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(torch.int32)
    return x
 
 
@torch.no_grad()
def check(model, output, elapsed, span, gap):
    t = lambda v: torch.tensor([float(v)])
    probs, eta = model(encode(output, model.window), t(elapsed), t(span), t(gap))
    return {"state": LABELS[int(probs[0].argmax())],
            "probs": dict(zip(LABELS, [round(float(p), 4) for p in probs[0]])),
            "eta_seconds": float(eta[0])}
 