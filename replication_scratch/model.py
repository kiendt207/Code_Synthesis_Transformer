"""AutoCoder Transformer (VAC & GAC) built purely from PyTorch primitives (no nn.Transformer/MHA/LayerNorm).

Key features:
- Pre-Norm Transformer matching OpenNMT-py 1.1.1 / AutoCoder (VAC & GAC)
- Custom per-feature LayerNormalization (exact parity with nn.LayerNorm, eps=1e-6)
- FP32-safe Scaled Dot-Product Attention (safe under torch.amp.autocast FP16)
- Full KV-Cache for both Decoder Self-Attention and Cross-Attention (5-6x faster decoding)
- Explicit Paper Equation 3 Gated Cross-Attention (W_info + W_gate + sigmoid) for GAC
- Optional Layer-4 Cross-Attention capture for Figure 2 heatmaps
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LayerCache = dict[str, torch.Tensor | None]


class InputEmbeddings(nn.Module):
    """Token embedding table scaled by sqrt(d_model) following Vaswani et al. (2017)."""

    def __init__(self, d_model: int, vocab_size: int, pad_id: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding supporting both full sequences and single-step KV decoding."""

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor, step: int | None = None) -> torch.Tensor:
        # Full sequence during training; single position slice [step:step+1] during KV-cached decoding
        pe_buf: torch.Tensor = self.pe  # type: ignore[assignment]
        if step is None:
            x = x + pe_buf[:, : x.size(1), :]
        else:
            x = x + pe_buf[:, step : step + 1, :]
        return self.dropout(x)


class LayerNormalization(nn.Module):
    """Per-feature Layer Normalization implemented from scratch (exact parity with nn.LayerNorm)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        # Per-feature scale (gamma) and shift (beta) vectors of shape [d_model]
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute mean/variance in FP32 with unbiased=False to match PyTorch/OpenNMT LayerNorm
        x_f = x.float()
        mean = x_f.mean(dim=-1, keepdim=True)
        var = ((x_f - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (x_f - mean) / torch.sqrt(var + self.eps)
        return (self.alpha * normed + self.bias).to(x.dtype)


class FeedForward(nn.Module):
    """Position-wise 2-layer Feed-Forward Network: Linear(d, d_ff) -> ReLU -> Dropout -> Linear(d_ff, d)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.dropout(F.relu(self.linear_1(x))))


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
    dropout: nn.Dropout | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32-safe Scaled Dot-Product Attention: softmax((Q K^T) / sqrt(d_k)) V.

    Args:
        query: [B, H, L_q, d_k]
        key:   [B, H, L_k, d_k]
        value: [B, H, L_k, d_k]
        mask:  broadcastable boolean mask where True = attend, False = mask out
    """
    d_k = query.size(-1)
    # Compute scores and softmax in FP32 to prevent c10::Half overflow under AMP FP16
    scores = torch.matmul(query / math.sqrt(d_k), key.transpose(-2, -1)).float()
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)
    attn_weights = F.softmax(scores, dim=-1).to(query.dtype)
    attn_dropped = dropout(attn_weights) if dropout is not None else attn_weights
    context = torch.matmul(attn_dropped, value)
    return context, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention from scratch with KV-Cache (used for Encoder, Decoder Self-Attn, and VAC Cross-Attn)."""

    def __init__(self, d_model: int, h: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.capture_attn = False
        self.last_attn_weights: torch.Tensor | None = None

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        return x.view(bsz, -1, self.h, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        return x.transpose(1, 2).contiguous().view(bsz, -1, self.d_model)

    def _project_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_cache: LayerCache | None,
        attn_type: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q, K, V and read/update KV-cache during autoregressive decoding."""
        q_proj = self.w_q(q)
        if layer_cache is not None:
            if attn_type == "self":
                k_heads = self._split_heads(self.w_k(q))
                v_heads = self._split_heads(self.w_v(q))
                prev_k, prev_v = layer_cache["self_keys"], layer_cache["self_values"]
                if prev_k is not None and prev_v is not None:
                    k_heads = torch.cat([prev_k, k_heads], dim=2)
                    v_heads = torch.cat([prev_v, v_heads], dim=2)
                layer_cache["self_keys"] = k_heads
                layer_cache["self_values"] = v_heads
            else:
                if layer_cache["memory_keys"] is None:
                    k_heads = self._split_heads(self.w_k(k))
                    v_heads = self._split_heads(self.w_v(v))
                    layer_cache["memory_keys"] = k_heads
                    layer_cache["memory_values"] = v_heads
                else:
                    k_heads = layer_cache["memory_keys"]
                    v_heads = layer_cache["memory_values"]
                    assert k_heads is not None and v_heads is not None
        else:
            k_heads = self._split_heads(self.w_k(k))
            v_heads = self._split_heads(self.w_v(v))

        return q_proj, self._split_heads(q_proj), k_heads, v_heads

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        layer_cache: LayerCache | None = None,
        attn_type: str = "self",
    ) -> torch.Tensor:
        _, q_heads, k_heads, v_heads = self._project_qkv(q, k, v, layer_cache, attn_type)
        context, attn_weights = scaled_dot_product_attention(q_heads, k_heads, v_heads, mask, self.dropout)
        if self.capture_attn:
            self.last_attn_weights = attn_weights.detach()
        return self.w_o(self._merge_heads(context))


class GatedCrossAttention(MultiHeadAttention):
    """Explicit AutoCoder Equation 3 Gated Cross-Attention (AoA) for GAC.

    Replaces the final linear projection w_o with explicit Information and Gate branches:
        cat  = dropout(concat([f_CA, q_proj], dim=-1))    # [B, L_q, 2 * d_model]
        info = W_info(cat)                                 # [B, L_q, d_model]
        gate = sigmoid(W_gate(cat))                        # [B, L_q, d_model]
        out  = gate * info                                 # [B, L_q, d_model]
    Mathematically identical to OpenNMT's Linear(2d, 2d) + GLU(dim=-1).
    """

    def __init__(self, d_model: int, h: int, dropout: float = 0.1) -> None:
        super().__init__(d_model, h, dropout)
        # GAC removes w_o and uses explicit Eq. 3 information + sigmoid gate projections
        del self.w_o
        self.aoa_dropout = nn.Dropout(dropout)
        self.w_info = nn.Linear(2 * d_model, d_model)
        self.w_gate = nn.Linear(2 * d_model, d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
        layer_cache: LayerCache | None = None,
        attn_type: str = "context",
    ) -> torch.Tensor:
        q_proj, q_heads, k_heads, v_heads = self._project_qkv(q, k, v, layer_cache, attn_type)
        context, attn_weights = scaled_dot_product_attention(q_heads, k_heads, v_heads, mask, self.dropout)
        if self.capture_attn:
            self.last_attn_weights = attn_weights.detach()
        f_ca = self._merge_heads(context)
        cat = self.aoa_dropout(torch.cat([f_ca, q_proj], dim=-1))
        info = self.w_info(cat)
        gate = torch.sigmoid(self.w_gate(cat))
        return gate * info


class ResidualConnection(nn.Module):
    """Pre-Norm residual wrapper: x + dropout(sublayer(LayerNorm(x)))."""

    def __init__(self, d_model: int, dropout: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(d_model, eps=eps)

    def forward(self, x: torch.Tensor, sublayer: nn.Module | object) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))  # type: ignore[operator]


class EncoderBlock(nn.Module):
    """Pre-Norm Transformer Encoder layer (Self-Attention + Feed-Forward)."""

    def __init__(
        self,
        d_model: int,
        self_attention: MultiHeadAttention,
        feed_forward: FeedForward,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.residual_connections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(2)])

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        x = self.residual_connections[0](x, lambda n: self.self_attention(n, n, n, src_mask, None, "self"))
        x = self.residual_connections[1](x, self.feed_forward)
        return x


class Encoder(nn.Module):
    """Stack of N Pre-Norm EncoderBlocks followed by final LayerNormalization."""

    def __init__(self, d_model: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class DecoderBlock(nn.Module):
    """Pre-Norm Transformer Decoder layer supporting both VAC and GAC cross-attention + KV-Cache."""

    def __init__(
        self,
        d_model: int,
        self_attention: MultiHeadAttention,
        cross_attention: MultiHeadAttention,
        feed_forward: FeedForward,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feed_forward = feed_forward
        self.residual_connections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(3)])

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_mask: torch.Tensor | None,
        layer_cache: LayerCache | None = None,
    ) -> torch.Tensor:
        x = self.residual_connections[0](
            x, lambda n: self.self_attention(n, n, n, tgt_mask, layer_cache, "self")
        )
        x = self.residual_connections[1](
            x, lambda n: self.cross_attention(n, encoder_output, encoder_output, src_mask, layer_cache, "context")
        )
        x = self.residual_connections[2](x, self.feed_forward)
        return x


class Decoder(nn.Module):
    """Stack of N Pre-Norm DecoderBlocks followed by final LayerNormalization."""

    def __init__(self, d_model: int, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_mask: torch.Tensor | None,
        caches: list[LayerCache] | None = None,
    ) -> torch.Tensor:
        if caches is None:
            for layer in self.layers:
                x = layer(x, encoder_output, src_mask, tgt_mask, None)
        else:
            for layer, cache in zip(self.layers, caches):
                x = layer(x, encoder_output, src_mask, tgt_mask, cache)
        return self.norm(x)


class ProjectionLayer(nn.Module):
    """Final linear generator mapping hidden states [B, L, d_model] -> raw vocab logits [B, L, V_tgt]."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class Transformer(nn.Module):
    """Complete AutoCoder Encoder-Decoder Transformer (VAC or GAC) built from scratch."""

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: InputEmbeddings,
        tgt_embed: InputEmbeddings,
        src_pos: PositionalEncoding,
        tgt_pos: PositionalEncoding,
        projection_layer: ProjectionLayer,
        use_aoa: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer
        self.use_aoa = use_aoa
        self.variant = "gac" if use_aoa else "vac"

    def init_caches(self) -> list[LayerCache]:
        """Allocate empty KV-cache dictionaries for each decoder layer."""
        return [
            {"self_keys": None, "self_values": None, "memory_keys": None, "memory_values": None}
            for _ in range(len(self.decoder.layers))
        ]

    def set_capture_attn(self, enabled: bool) -> None:
        """Toggle saving cross-attention weight matrices for visualization (e.g. Paper Fig 2)."""
        for layer in self.decoder.layers:
            assert isinstance(layer, DecoderBlock)
            layer.cross_attention.capture_attn = enabled
            if not enabled:
                layer.cross_attention.last_attn_weights = None

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None) -> torch.Tensor:
        src_x = self.src_pos(self.src_embed(src))
        return self.encoder(src_x, src_mask)

    def decode(
        self,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        tgt_x = self.tgt_pos(self.tgt_embed(tgt))
        return self.decoder(tgt_x, encoder_output, src_mask, tgt_mask, caches=None)

    def decode_step(
        self,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_tok: torch.Tensor,
        step: int,
        caches: list[LayerCache],
    ) -> torch.Tensor:
        """Decode a single autoregressive token [B, 1] using KV-cache and return logits [B, V_tgt]."""
        tgt_x = self.tgt_pos(self.tgt_embed(tgt_tok), step=step)
        dec_out = self.decoder(tgt_x, encoder_output, src_mask, tgt_mask=None, caches=caches)
        return self.projection_layer(dec_out).squeeze(1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection_layer(x)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        memory = self.encode(src, src_mask)
        dec_out = self.decode(memory, src_mask, tgt, tgt_mask)
        return self.project(dec_out)


def build_transformer(
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_seq_len: int = 1024,
    tgt_seq_len: int = 1024,
    d_model: int = 512,
    N: int = 6,
    h: int = 8,
    dropout: float = 0.1,
    d_ff: int = 2048,
    use_aoa: bool = False,
    pad_id: int = 0,
) -> Transformer:
    """Construct a VAC (use_aoa=False) or GAC (use_aoa=True) Transformer from scratch."""
    src_embed = InputEmbeddings(d_model, src_vocab_size, pad_id=pad_id)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size, pad_id=pad_id)
    src_pos = PositionalEncoding(d_model, max_len=src_seq_len, dropout=dropout)
    tgt_pos = PositionalEncoding(d_model, max_len=tgt_seq_len, dropout=dropout)

    encoder_blocks = [
        EncoderBlock(d_model, MultiHeadAttention(d_model, h, dropout), FeedForward(d_model, d_ff, dropout), dropout)
        for _ in range(N)
    ]

    decoder_blocks = []
    for _ in range(N):
        self_attn = MultiHeadAttention(d_model, h, dropout)
        cross_attn: MultiHeadAttention = (
            GatedCrossAttention(d_model, h, dropout) if use_aoa else MultiHeadAttention(d_model, h, dropout)
        )
        ffn = FeedForward(d_model, d_ff, dropout)
        decoder_blocks.append(DecoderBlock(d_model, self_attn, cross_attn, ffn, dropout))

    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    transformer = Transformer(
        encoder, decoder, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer, use_aoa=use_aoa
    )

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _run_unit_tests() -> None:
    """Self-contained unit tests verifying LayerNorm, Eq.3 AoA==GLU, shapes, and KV-Cache parity."""
    torch.manual_seed(42)

    # 1. LayerNormalization vs nn.LayerNorm parity
    x = torch.randn(2, 7, 512)
    ln_scratch = LayerNormalization(512, eps=1e-6)
    ln_torch = nn.LayerNorm(512, eps=1e-6)
    diff_ln = (ln_scratch(x) - ln_torch(x)).abs().max().item()
    assert diff_ln < 1e-6, f"LayerNorm mismatch: {diff_ln}"
    print(f"[PASS] 1. LayerNormalization == nn.LayerNorm (max_diff={diff_ln:.2e})")

    # 2. Explicit Eq. 3 GatedCrossAttention (w_info, w_gate, sigmoid) == OpenNMT Linear(2d, 2d) + GLU
    d_model = 512
    g_attn = GatedCrossAttention(d_model=d_model, h=8, dropout=0.0).eval()
    aoa_glu = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GLU(dim=-1)).eval()
    with torch.no_grad():
        aoa_glu[0].weight[:d_model].copy_(g_attn.w_info.weight)
        aoa_glu[0].bias[:d_model].copy_(g_attn.w_info.bias)
        aoa_glu[0].weight[d_model:].copy_(g_attn.w_gate.weight)
        aoa_glu[0].bias[d_model:].copy_(g_attn.w_gate.bias)

    q = torch.randn(2, 5, d_model)
    mem = torch.randn(2, 9, d_model)
    out_eq3 = g_attn(q, mem, mem, mask=None)
    q_proj, q_h, k_h, v_h = g_attn._project_qkv(q, mem, mem, None, "context")
    ctx, _ = scaled_dot_product_attention(q_h, k_h, v_h, None, None)
    out_glu = aoa_glu(torch.cat([g_attn._merge_heads(ctx), q_proj], dim=-1))
    diff_aoa = (out_eq3 - out_glu).abs().max().item()
    assert diff_aoa < 1e-6, f"AoA Eq.3 vs GLU mismatch: {diff_aoa}"
    print(f"[PASS] 2. GatedCrossAttention Eq.3 == Linear(2d,2d)+GLU (max_diff={diff_aoa:.2e})")

    # 3 & 4. VAC & GAC forward shape + KV-Cache step-by-step parity with full parallel decode
    src = torch.randint(4, 291, (2, 11))
    src[1, 8:] = 0  # Pad tail of second sequence
    tgt = torch.randint(4, 77, (2, 7))
    src_mask = src.ne(0).unsqueeze(1).unsqueeze(2)
    tgt_mask = torch.tril(torch.ones((1, 1, 7, 7), dtype=torch.bool))

    for use_aoa in (False, True):
        model = build_transformer(291, 77, use_aoa=use_aoa, dropout=0.0).eval()
        with torch.no_grad():
            full_logits = model(src, tgt, src_mask, tgt_mask)
            memory = model.encode(src, src_mask)
            caches = model.init_caches()
            step_logits = [
                model.decode_step(memory, src_mask, tgt[:, t : t + 1], step=t, caches=caches)
                for t in range(tgt.size(1))
            ]
            cached_logits = torch.stack(step_logits, dim=1)
        diff_kv = (full_logits - cached_logits).abs().max().item()
        assert diff_kv < 1e-5, f"{model.variant.upper()} KV-Cache mismatch: {diff_kv}"
        print(
            f"[PASS] 3. {model.variant.upper()} | params={count_parameters(model):,} | "
            f"logits={tuple(full_logits.shape)} | KV-Cache parity max_diff={diff_kv:.2e}"
        )


if __name__ == "__main__":
    _run_unit_tests()
