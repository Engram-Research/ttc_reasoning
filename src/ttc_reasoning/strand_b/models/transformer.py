"""Decoder-only transformer for the from-scratch tier (Tier X).

Positional encoding is a pre-registered factor: "rope" or "nope" (no positional encoding; causal
masking alone carries order).

Looping (B-loop): with n_unique > 0 the model holds n_unique distinct blocks and applies them
cyclically for n_layers block applications, i.e. n_layers / n_unique loops of a shared stack. `inject`
re-adds the input embedding at the start of every loop after the first (Yang et al. 2023; Geiping et
al. 2025). `model.depth` is the number of block applications and can be changed after training to
evaluate with more or fewer loops.

Two opt-in loop variants (round 3, 5 Dec; defaults leave every earlier model unchanged): `loop_emb` adds a learned,
zero-initialised embedding of the loop index at the start of each loop (indices past the table reuse the last row),
and `res_scale` multiplies every block's residual update (1/sqrt(T) style scaling, cf. LOOM 2026).
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
  vocab_size: int
  n_layers: int = 4
  d_model: int = 256
  n_heads: int = 4
  head_dim: int = 0  # 0: d_model // n_heads. Otherwise attention width is n_heads * head_dim, decoupled from d_model
  d_ff_mult: int = 4
  d_ff: int | None = None  # explicit MLP width; None: d_ff_mult * d_model
  # RoPE inverse frequencies per (layer, head, pair), nested lists L x H x hd/2; None: the standard grid. Set by
  # weightspace/subcompress.py when sliced heads keep their original rotary frequencies.
  rope_inv_freq: list | None = None
  max_len: int = 4096
  pos: Literal["rope", "nope"] = "rope"
  dropout: float = 0.0
  n_unique: int = 0  # 0: n_layers distinct blocks (no looping)
  inject: bool = False
  loop_emb: bool = False  # looped models: learned loop-index embedding, added at the start of each loop
  max_loops: int = 64  # rows of the loop-index table
  res_scale: float = 1.0  # multiplies each attention and MLP residual update

  @property
  def hd(self) -> int:
    return self.head_dim or self.d_model // self.n_heads

  @property
  def ff(self) -> int:
    return self.d_ff or self.d_ff_mult * self.d_model


def _rope_cache(head_dim: int, max_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
  inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
  freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
  return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  # x: (B, H, T, D); rotate pairs (even, odd)
  x1, x2 = x[..., 0::2], x[..., 1::2]
  out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
  return out.flatten(-2)


class Block(nn.Module):
  def __init__(self, cfg: ModelConfig):
    super().__init__()
    self.n_heads, self.hd = cfg.n_heads, cfg.hd
    self.dropout = cfg.dropout
    self.register_buffer("rope_inv", None, persistent=False)  # (H, hd/2) per-head RoPE frequencies (set by Transformer)
    self.res_scale = cfg.res_scale
    self.ln1 = nn.LayerNorm(cfg.d_model)
    self.qkv = nn.Linear(cfg.d_model, 3 * cfg.n_heads * cfg.hd, bias=False)
    self.proj = nn.Linear(cfg.n_heads * cfg.hd, cfg.d_model, bias=False)
    self.ln2 = nn.LayerNorm(cfg.d_model)
    self.mlp = nn.Sequential(
      nn.Linear(cfg.d_model, cfg.ff, bias=False),
      nn.GELU(),
      nn.Linear(cfg.ff, cfg.d_model, bias=False),
    )

  def forward(
    self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None, cache: dict | None = None
  ) -> torch.Tensor:
    """`cache` (generation only): a dict holding this application's keys and values, preallocated to
    cache["cap"] positions on the prompt pass (growing it by concatenation fragments the MPS allocator on long
    CoT); afterwards x is one new position, which attends to every cached position."""
    b, t, _ = x.shape
    q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
    pos0 = cache.get("n", 0) if cache is not None else 0
    if rope is not None and self.rope_inv is not None:
      ang = torch.arange(pos0, pos0 + t, device=x.device, dtype=torch.float32)[None, :, None] * self.rope_inv[:, None]
      q, k = _apply_rope(q, ang.cos(), ang.sin()), _apply_rope(k, ang.cos(), ang.sin())
    elif rope is not None:
      cos, sin = rope[0][pos0 : pos0 + t], rope[1][pos0 : pos0 + t]
      q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
    if cache is not None:
      if pos0:
        assert t == 1, "cached steps feed one position at a time"
      else:
        shape = (b, self.n_heads, max(cache.get("cap", 0), t), self.hd)
        cache["k"], cache["v"] = k.new_empty(shape), v.new_empty(shape)
      cache["k"][:, :, pos0 : pos0 + t], cache["v"][:, :, pos0 : pos0 + t] = k, v
      cache["n"] = pos0 + t
      k, v = cache["k"][:, :, : pos0 + t], cache["v"][:, :, : pos0 + t]
    drop = self.dropout if self.training else 0.0
    att = F.scaled_dot_product_attention(q, k, v, is_causal=pos0 == 0, dropout_p=drop)
    x = x + self.res_scale * self.proj(att.transpose(1, 2).reshape(b, t, self.n_heads * self.hd))
    return x + self.res_scale * self.mlp(self.ln2(x))


class Transformer(nn.Module):
  def __init__(self, cfg: ModelConfig):
    super().__init__()
    assert cfg.head_dim or cfg.d_model % cfg.n_heads == 0
    self.cfg = cfg
    self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
    self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_unique or cfg.n_layers))
    self.depth = cfg.n_layers
    if cfg.loop_emb:
      self.loop_embed = nn.Parameter(torch.zeros(cfg.max_loops, cfg.d_model))
    self.ln_f = nn.LayerNorm(cfg.d_model)
    self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    if cfg.pos == "rope":
      cos, sin = _rope_cache(cfg.hd, cfg.max_len)
      self.register_buffer("rope_cos", cos, persistent=False)
      self.register_buffer("rope_sin", sin, persistent=False)
    if cfg.rope_inv_freq is not None:
      for i, b in enumerate(self.blocks):
        b.rope_inv = torch.tensor(cfg.rope_inv_freq[i], dtype=torch.float32)

  def forward(self, input_ids: torch.Tensor, return_hidden: bool = False):
    x = e = self.embed(input_ids)
    rope = (self.rope_cos, self.rope_sin) if self.cfg.pos == "rope" else None
    hidden, nb = [], len(self.blocks)
    for i in range(self.depth):
      x = self._loop_start(x, e, i, nb)
      x = self.blocks[i % nb](x, rope)
      if return_hidden:
        hidden.append(x)
    logits = self.head(self.ln_f(x))
    return (logits, hidden) if return_hidden else logits

  def _loop_start(self, x: torch.Tensor, e: torch.Tensor, i: int, nb: int) -> torch.Tensor:
    if i % nb:
      return x
    if self.cfg.inject and i:
      x = x + e
    if self.cfg.loop_emb:
      x = x + self.loop_embed[min(i // nb, self.cfg.max_loops - 1)]
    return x

  @torch.no_grad()
  def greedy_extend(self, ids: torch.Tensor, n_new: int, n_cls: int) -> torch.Tensor:
    """Greedy generation of n_new tokens restricted to the first n_cls task tokens, with a KV cache per
    block application (so loops and stitched schedules, which reuse a block, keep separate caches).
    Identical to re-running forward() on the growing sequence (tests/strand_b/test_transformer.py)."""
    rope = (self.rope_cos, self.rope_sin) if self.cfg.pos == "rope" else None
    caches = [{"cap": ids.shape[1] + n_new} for _ in range(self.depth)]
    nb = len(self.blocks)

    def step(tok: torch.Tensor) -> torch.Tensor:
      x = e = self.embed(tok)
      for i in range(self.depth):
        x = self._loop_start(x, e, i, nb)
        x = self.blocks[i % nb](x, rope, caches[i])
      return self.head(self.ln_f(x[:, -1]))[:, :n_cls].argmax(-1, keepdim=True)

    nxt = step(ids)
    out = [ids, nxt]
    for _ in range(n_new - 1):
      nxt = step(nxt)
      out.append(nxt)
    return torch.cat(out, dim=1)

  def loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = self(input_ids)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)

  def num_params(self) -> int:
    return sum(p.numel() for p in self.parameters())
