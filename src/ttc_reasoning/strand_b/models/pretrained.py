"""Tier P: a pretrained Hugging Face decoder (or the same configuration, randomly initialised) fine-tuned
on the word-problem format (strand_b_proposal.md section 5.2).

The task vocabulary (group elements, then specials) is mapped onto distinct existing single tokens of the
model's vocabulary, chosen deterministically from the tokenizer. Logits are computed only for those
tokens, from the corresponding rows of the output embedding, so tied embeddings stay tied and the
~150k-way head is never materialised. The interface matches `Transformer`: forward(ids) -> logits over the
task vocabulary, loss(ids, labels), num_params().

Partial re-initialisation (round 3, 5 Dec): init="rand_embed" keeps the pretrained blocks and final norm and
re-initialises the input and output embedding matrices (one matrix when they are tied); init="rand_blocks" keeps the
pretrained embeddings and re-initialises everything else. Random values come from the model's own initialiser
(`from_config`), as for init="random".

Admission: dense decoders with full softmax attention in every layer. `set_layer_schedule` repeats or
reorders decoder layers (stitching, loop retrofit); it is supported for the admitted model types only.
"""

import torch
import torch.nn.functional as F
from torch import nn

ADMITTED = {"qwen3", "llama", "olmo2", "gpt_neox"}


def pick_tokens(tokenizer, n: int) -> list[int]:
  """First n plain lower-case word tokens with a leading space (stable single tokens in BPE vocabularies)."""
  special = set(tokenizer.all_special_ids)
  out = []
  for i in range(len(tokenizer)):
    if i in special:
      continue
    t = tokenizer.decode([i])
    if len(t) >= 4 and t[0] == " " and t[1:].isascii() and t[1:].isalpha() and t[1:].islower():
      out.append(i)
      if len(out) == n:
        return out
  raise ValueError(f"tokenizer has fewer than {n} plain word tokens")


def embedding_params(lm) -> set[str]:
  """Parameter names of the input and output embedding matrices (one name when they are tied)."""
  ids = {id(lm.get_input_embeddings().weight), id(lm.get_output_embeddings().weight)}
  return {n for n, p in lm.named_parameters() if id(p) in ids}


@torch.no_grad()
def reinit_part(lm, fresh, embeddings: bool) -> list[str]:
  """Copy the embedding matrices (embeddings=True) or every other parameter (False) from `fresh` into `lm`."""
  emb = embedding_params(lm)
  src = dict(fresh.named_parameters())
  done = []
  for n, p in lm.named_parameters():
    if (n in emb) == embeddings:
      p.copy_(src[n])
      done.append(n)
  return done


class PretrainedLM(nn.Module):
  def __init__(
    self,
    name: str,
    vocab_size: int,
    init: str = "pretrained",  # pretrained | random | rand_embed | rand_blocks | config (overwritten by a checkpoint)
    grad_ckpt: bool = False,
    allow_any: bool = False,
    revision: str = "",  # Hugging Face revision, e.g. a Pythia training checkpoint ("step1000")
    shape: dict | None = None,  # config overrides for a shrunken same-family model (random init only): graft donors
  ):
    super().__init__()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    rev = {"revision": revision} if revision else {}
    config = AutoConfig.from_pretrained(name, **rev)
    if config.model_type not in ADMITTED and not allow_any:
      raise ValueError(f"{name}: model_type {config.model_type} is not admitted (strand_b_proposal.md 5.2)")
    if shape:
      if init not in ("random", "config"):
        raise ValueError("shape overrides need init random/config")
      d = config.to_dict()
      d.update(shape)
      d.pop("layer_types", None)  # recomputed for the new depth
      config = type(config)(**d)
    if init in ("pretrained", "rand_embed", "rand_blocks"):
      self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa", **rev)
      if init != "pretrained":
        fresh = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="sdpa")
        reinit_part(self.lm, fresh, embeddings=init == "rand_embed")
        del fresh
    elif init in ("random", "config"):
      self.lm = AutoModelForCausalLM.from_config(config, dtype=torch.float32, attn_implementation="sdpa")
    else:
      raise ValueError(f"unknown init {init!r}")
    if grad_ckpt:
      self.lm.gradient_checkpointing_enable()
    tok = AutoTokenizer.from_pretrained(name, **rev)
    self.register_buffer("tok_map", torch.tensor(pick_tokens(tok, vocab_size)), persistent=True)
    self.hf_name, self.init, self.vocab_size, self.revision = name, init, vocab_size, revision
    self.shape = dict(shape or {})
    self.body = self.lm.get_decoder()
    self.out_emb = self.lm.get_output_embeddings()
    self._layers = list(self.body.layers)
    self.n_layers = len(self._layers)
    self.stitched = False

  def set_layer_schedule(self, schedule: list[int]) -> None:
    self.body.layers = nn.ModuleList(self._layers[i] for i in schedule)
    self.body.config.num_hidden_layers = len(schedule)  # decoders iterate layers[: num_hidden_layers]
    if getattr(self.body.config, "layer_types", None):  # Qwen3 indexes the attention type by position
      self._layer_types = getattr(self, "_layer_types", None) or list(self.body.config.layer_types)
      self.body.config.layer_types = [self._layer_types[i] for i in schedule]
    self.stitched = schedule != list(range(self.n_layers))

  def _logits(self, h: torch.Tensor) -> torch.Tensor:
    w = self.out_emb.weight[self.tok_map]
    out = h @ w.T
    if getattr(self.out_emb, "bias", None) is not None:
      out = out + self.out_emb.bias[self.tok_map]
    return out

  def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    h = self.body(input_ids=self.tok_map[input_ids], use_cache=False).last_hidden_state
    return self._logits(h)

  def loss(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = self(input_ids)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100)

  @torch.no_grad()
  def greedy_extend(self, ids: torch.Tensor, n_new: int, n_cls: int) -> torch.Tensor:
    """Greedy generation of n_new tokens restricted to the first n_cls task tokens, with a KV cache
    (without one when layers are repeated, since repeated layers share a cache index)."""
    if self.stitched:
      for _ in range(n_new):
        nxt = self(ids)[:, -1, :n_cls].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
      return ids
    out = self.body(input_ids=self.tok_map[ids], use_cache=True)
    past = out.past_key_values
    nxt = self._logits(out.last_hidden_state[:, -1:])[:, -1, :n_cls].argmax(-1, keepdim=True)
    ids = torch.cat([ids, nxt], dim=1)
    for _ in range(n_new - 1):
      out = self.body(input_ids=self.tok_map[nxt], past_key_values=past, use_cache=True)
      past = out.past_key_values
      nxt = self._logits(out.last_hidden_state)[:, -1, :n_cls].argmax(-1, keepdim=True)
      ids = torch.cat([ids, nxt], dim=1)
    return ids

  def num_params(self) -> int:
    return sum(p.numel() for p in self.lm.parameters())

  def ckpt_meta(self) -> dict:
    meta = {"name": self.hf_name, "init": self.init, "vocab_size": self.vocab_size, "revision": self.revision}
    return meta | ({"shape": self.shape} if self.shape else {})


def load_model(path, device) -> nn.Module:
  """Load a model.pt written by either trainer (Tier X/M Transformer or Tier P PretrainedLM)."""
  from ttc_reasoning.strand_b.models.transformer import ModelConfig, Transformer

  ckpt = torch.load(path, map_location=device, weights_only=False)
  if "hf" in ckpt:
    hf = ckpt["hf"]
    model = PretrainedLM(
      hf["name"], hf["vocab_size"], init="config", revision=hf.get("revision", ""), shape=hf.get("shape")
    )
  else:
    model = Transformer(ModelConfig(**ckpt["model_cfg"]))
  model.load_state_dict(ckpt["state_dict"])
  return model.to(device)
