"""AutoCoder VAC and GAC models built with PyTorch built-in nn.Transformer modules."""

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding matching Attention Is All You Need / OpenNMT."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1024) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Register as non-trainable buffer with shape [1, max_len, d_model] for batch_first=True
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class AutoCoderDecoderLayerLib(nn.TransformerDecoderLayer):
    """PyTorch TransformerDecoderLayer with optional AoA Gated Cross-Attention and attention capture."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_aoa: bool = False,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            layer_norm_eps=layer_norm_eps,
            batch_first=True,
            norm_first=True,
        )
        self.use_aoa = use_aoa
        self.capture_attn = False
        self.last_cross_attn: torch.Tensor | None = None

        if use_aoa:
            # Gated Cross-Attention (AoA): Linear(2d -> 2d) followed by GLU(dim=-1)
            self.aoa_dropout = nn.Dropout(dropout)
            self.aoa_gate = nn.Sequential(
                nn.Linear(2 * d_model, 2 * d_model),
                nn.GLU(dim=-1),
            )

    def _mha_block(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        # Use fast SDPA kernel during training; collect per-head weights only when capture_attn=True
        attn_out, attn_weights = self.multihead_attn(
            x,
            mem,
            mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=self.capture_attn,
            average_attn_weights=False,
            is_causal=is_causal,
        )
        if self.capture_attn:
            self.last_cross_attn = attn_weights.detach()

        if self.use_aoa:
            # Concatenate cross-attention context and decoder query, then filter via GLU gate
            attn_out = self.aoa_gate(self.aoa_dropout(torch.cat([attn_out, x], dim=-1)))
        return self.dropout2(attn_out)


class AutoCoderPyTorchLib(nn.Module):
    """AutoCoder Encoder-Decoder (VAC or GAC) implemented using PyTorch nn.Transformer modules."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_aoa: bool = False,
        pad_id: int = 0,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_aoa = use_aoa
        self.variant = "gac" if use_aoa else "vac"
        self.pad_id = pad_id

        # Separate source and target embeddings (matches share_embeddings=False in ckpt['opt'])
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.src_pe = SinusoidalPositionalEncoding(d_model, dropout=dropout, max_len=max_len)
        self.tgt_pe = SinusoidalPositionalEncoding(d_model, dropout=dropout, max_len=max_len)

        # Pre-Norm Transformer Encoder using PyTorch built-in layers
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            layer_norm_eps=1e-6,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model, eps=1e-6),
            enable_nested_tensor=False,
        )

        # Pre-Norm Transformer Decoder (standard for VAC, AoA-gated for GAC)
        dec_layer = AutoCoderDecoderLayerLib(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            use_aoa=use_aoa,
            layer_norm_eps=1e-6,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model, eps=1e-6),
        )

        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Apply Glorot/Xavier uniform initialization to all 2D+ weight matrices."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def set_capture_attn(self, enabled: bool) -> None:
        """Enable or disable cross-attention weight capture in decoder layers (for Fig 2)."""
        for layer in self.decoder.layers:
            if isinstance(layer, AutoCoderDecoderLayerLib):
                layer.capture_attn = enabled
                if not enabled:
                    layer.last_cross_attn = None

    def encode(self, src_ids: torch.Tensor, src_key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Encode source natural-language descriptions into memory representations."""
        src_x = self.src_pe(self.src_emb(src_ids) * math.sqrt(self.d_model))
        return self.encoder(src_x, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode shifted LISP target tokens into vocabulary logits [B, T_tgt, V_tgt]."""
        tgt_x = self.tgt_pe(self.tgt_emb(tgt_in) * math.sqrt(self.d_model))
        dec_out = self.decoder(
            tgt=tgt_x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.generator(dec_out)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Full teacher-forcing forward pass returning unnormalized logits [B, T_tgt, V_tgt]."""
        memory = self.encode(src_ids, src_key_padding_mask)
        return self.decode(
            tgt_in=tgt_in,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick local sanity check for both VAC and GAC forward + backward passes
    bsz, src_len, tgt_len = 4, 24, 32
    src_ids = torch.randint(4, 291, (bsz, src_len))
    tgt_in = torch.randint(4, 77, (bsz, tgt_len))
    tgt_mask = torch.triu(torch.ones((tgt_len, tgt_len), dtype=torch.bool), diagonal=1)
    src_pad = src_ids.eq(0)
    tgt_pad = tgt_in.eq(0)

    for use_aoa in (False, True):
        model = AutoCoderPyTorchLib(src_vocab_size=291, tgt_vocab_size=77, use_aoa=use_aoa)
        logits = model(src_ids, tgt_in, tgt_mask, src_pad, tgt_pad)
        loss = logits.sum()
        loss.backward()
        print(
            f"{model.variant.upper()} | params={count_parameters(model):,} | "
            f"logits={tuple(logits.shape)} | backward OK"
        )
