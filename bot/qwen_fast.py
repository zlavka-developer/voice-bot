"""Lean CPU inference helpers for Qwen3-TTS.

The stock implementation calls HuggingFace ``generate()`` on the small "code predictor"
transformer once per audio frame (15 autoregressive steps each time).  On CPU that Python
overhead plus memory traffic dominates.  ``FastCodePredictor`` re-implements exactly the same
computation as a tight loop over the module's own weights (optionally int8-quantized).
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


class FastCodePredictor:
    def __init__(self, code_predictor, quantize: bool = False):
        cp = code_predictor
        self.cp = cp
        cfg = cp.config
        self.eps = cfg.rms_norm_eps
        self.n_steps = cfg.num_code_groups - 1          # 15 residual codebooks
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.rep = self.n_heads // self.n_kv
        self.max_len = self.n_steps + 2
        model = cp.model
        if quantize:
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        self.layers = list(model.layers)
        self.final_norm_w = model.norm.weight
        self.embeds = list(cp.model.codec_embedding)     # float embeddings (never quantized)
        self.heads = list(cp.lm_head)
        self.proj = cp.small_to_mtp_projection
        # rotary tables for positions 0..max_len-1 (standard 1-D RoPE, same as the module computes)
        inv_freq = model.rotary_emb.inv_freq.float()
        pos = torch.arange(self.max_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos, self.sin = emb.cos(), emb.sin()        # [max_len, head_dim]

    def _rope(self, x: torch.Tensor, p: int) -> torch.Tensor:
        half = x.shape[-1] // 2
        rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * self.cos[p] + rot * self.sin[p]

    def _step(self, x: torch.Tensor, p: int, K: list, V: list) -> torch.Tensor:
        """One token (position p) through all layers. x: [B, hidden]."""
        B = x.shape[0]
        for i, layer in enumerate(self.layers):
            att = layer.self_attn
            h = _rms(x, layer.input_layernorm.weight, self.eps)
            q = _rms(att.q_proj(h).view(B, self.n_heads, self.head_dim), att.q_norm.weight, self.eps)
            k = _rms(att.k_proj(h).view(B, self.n_kv, self.head_dim), att.k_norm.weight, self.eps)
            v = att.v_proj(h).view(B, self.n_kv, self.head_dim)
            q, k = self._rope(q, p), self._rope(k, p)
            K[i][:, :, p], V[i][:, :, p] = k, v
            keys = K[i][:, :, : p + 1].repeat_interleave(self.rep, dim=1)      # [B, heads, p+1, d]
            vals = V[i][:, :, : p + 1].repeat_interleave(self.rep, dim=1)
            w = torch.softmax(torch.matmul(keys, q.unsqueeze(-1)).squeeze(-1) * att.scaling, dim=-1)  # [B, heads, p+1]
            o = torch.matmul(w.unsqueeze(-2), vals).squeeze(-2).reshape(B, -1)
            x = x + att.o_proj(o)
            h = _rms(x, layer.post_attention_layernorm.weight, self.eps)
            mlp = layer.mlp
            x = x + mlp.down_proj(F.silu(mlp.gate_proj(h)) * mlp.up_proj(h))
        return _rms(x, self.final_norm_w, self.eps)

    @torch.inference_mode()
    def generate(self, inputs_embeds, max_new_tokens=None, do_sample=True, top_p=1.0, top_k=50,
                 temperature=0.9, **_unused):
        """Drop-in replacement for ``code_predictor.generate`` (returns an object with ``.sequences``)."""
        B = inputs_embeds.shape[0]
        x_all = self.proj(inputs_embeds)                 # [B, 2, hidden]
        K = [x_all.new_zeros(B, self.n_kv, self.max_len, self.head_dim) for _ in self.layers]
        V = [x_all.new_zeros(B, self.n_kv, self.max_len, self.head_dim) for _ in self.layers]
        self._step(x_all[:, 0], 0, K, V)
        h = self._step(x_all[:, 1], 1, K, V)
        tokens = []
        for s in range(self.n_steps):
            logits = self.heads[s](h)
            if do_sample:
                logits = logits / max(float(temperature or 1.0), 1e-5)
                if top_k and top_k < logits.shape[-1]:
                    kth = torch.topk(logits, int(top_k), dim=-1).values[..., -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                if top_p is not None and top_p < 1.0:
                    sl, si = torch.sort(logits, descending=True, dim=-1)
                    cum = torch.softmax(sl, dim=-1).cumsum(-1)
                    remove = cum - torch.softmax(sl, dim=-1) > top_p
                    sl = sl.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(-1, si, sl)
                tok = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(-1)
            else:
                tok = logits.argmax(-1)
            tokens.append(tok)
            if s + 1 < self.n_steps:
                h = self._step(self.proj(self.embeds[s](tok)), s + 2, K, V)
        return SimpleNamespace(sequences=torch.stack(tokens, dim=1))


def install_fast_code_predictor(tts_model, quantize: bool = False) -> FastCodePredictor:
    """Patch a loaded Qwen3TTSModel so the talker uses the lean code predictor loop."""
    talker = tts_model.model.talker
    fast = FastCodePredictor(talker.code_predictor, quantize=quantize)
    object.__setattr__(talker.code_predictor, "generate", fast.generate)
    return fast


class _HalfPrecisionEmbedding(torch.nn.Module):
    """Embedding table kept in bfloat16 (as shipped) and cast to float32 on lookup.

    The text-token table has 150k x 2048 entries: 1.2 GB in float32. The checkpoint stores
    bfloat16 anyway, so this halves it with no loss. The tensor is a plain attribute (not a
    parameter) so the model's reported dtype stays float32.
    """

    def __init__(self, embedding: torch.nn.Embedding):
        super().__init__()
        self.half = embedding.weight.detach().to(torch.bfloat16)
        self.num_embeddings = embedding.num_embeddings
        self.embedding_dim = embedding.embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.half).to(torch.float32)


def shrink_text_embedding(tts_model) -> None:
    inner = tts_model.model.talker.model
    inner.text_embedding = _HalfPrecisionEmbedding(inner.text_embedding)
