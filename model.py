
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EngineConfig:
    in_ch: int = 18
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 768
    policy_planes: int = 73  # 56 queen rays + 8 knight + 9 underpromotions
    val_ch: int = 32
    dropout: float = 0.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.w


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: EngineConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.h = cfg.n_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.drop = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, self.hd).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # bidirectional attention across all 64 squares
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop if self.training else 0.0, is_causal=False
        )
        return self.proj(y.transpose(1, 2).contiguous().view(b, n, d))


class SwiGLU(nn.Module):
    def __init__(self, cfg: EngineConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: EngineConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.n1(x)))
        x = x + self.drop(self.ffn(self.n2(x)))
        return x


class ChessTransformer(nn.Module):
    def __init__(self, cfg: EngineConfig):
        super().__init__()
        self.cfg = cfg

        # 64-square tokenization + learned board positional embeddings
        self.in_proj = nn.Linear(cfg.in_ch, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 64, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)

        # per-square policy head -> (B, 64, 73) -> (B, 4672)
        self.pol_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.policy_planes),
        )

        # spatially preserving value head -> WDL logits (B, 3)
        self.val_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.val_ch),
            nn.GELU(),
        )
        self.val_head = nn.Sequential(
            nn.Linear(64 * cfg.val_ch, 256),
            nn.GELU(),
            nn.Linear(256, 3),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # depth-scaled residual projections for stable pre-norm training
        res_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        for blk in self.blocks:
            blk.attn.proj.weight.data.mul_(res_scale)
            blk.ffn.w3.weight.data.mul_(res_scale)

    def forward(
        self, x: torch.Tensor, legal_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert x.shape[1:] == (64, self.cfg.in_ch), f"expected (B, 64, {self.cfg.in_ch}), got {tuple(x.shape)}"
        b = x.size(0)

        h = self.in_proj(x) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        pol = self.pol_head(h).reshape(b, -1)
        if legal_mask is not None:
            pol = pol.masked_fill(~legal_mask, torch.finfo(pol.dtype).min)

        v = self.val_proj(h).reshape(b, -1)
        wdl = self.val_head(v)
        return pol, wdl

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, legal_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference helper for PUCT MCTS: returns (policy_probs, scalar_value)."""
        pol_logits, wdl_logits = self.forward(x, legal_mask)
        pol = F.softmax(pol_logits, dim=-1)
        wdl = F.softmax(wdl_logits, dim=-1)
        val = wdl[:, 0] - wdl[:, 2]  # expected outcome in [-1, 1]
        return pol, val


if __name__ == "__main__":
    cfg = EngineConfig()
    net = ChessTransformer(cfg)
    n_params = sum(p.numel() for p in net.parameters())

    ip = torch.randn(4, 64, cfg.in_ch)
    mask = torch.zeros(4, 64 * cfg.policy_planes, dtype=torch.bool)
    mask[:, :20] = True  # mock 20 legal opening moves

    # training path + grad check
    pol_logits, wdl_logits = net(ip, legal_mask=mask)
    assert pol_logits.shape == (4, 4672)
    assert wdl_logits.shape == (4, 3)

    target_move = torch.randint(0, 20, (4,))
    target_wdl = torch.tensor([0, 1, 2, 1])
    loss = F.cross_entropy(pol_logits, target_move) + F.cross_entropy(wdl_logits, target_wdl)
    loss.backward()

    # mcts inference path check
    net.eval()
    pol_probs, val = net.predict(ip, legal_mask=mask)
    assert torch.allclose(pol_probs.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert (pol_probs[:, 20:] == 0).all()
    assert (val >= -1.0).all() and (val <= 1.0).all()

    print(f"ok | params: {n_params / 1e6:.2f}M | loss: {loss.item():.4f} | val: {val.tolist()}")
