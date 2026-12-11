"""Run exact OpenNMT-py 1.1.1 VAC/GAC inference on PyTorch 2.x with KV-cache."""

import argparse
import gc
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from inspect_checkpoints import extract_vocabs, load_opennmt_checkpoint


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load examples from a .jsonl or .jsonl.gz file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class OpenNMTMultiHeadAttention(nn.Module):
    """Exact OpenNMT-py 1.1.1 MultiHeadedAttention (supports standard VAC and AoA GAC)."""

    def __init__(self, d_model: int, heads: int, use_aoa: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.d_k = d_model // heads
        self.use_aoa = use_aoa

        self.linear_keys = nn.Linear(d_model, d_model)
        self.linear_values = nn.Linear(d_model, d_model)
        self.linear_query = nn.Linear(d_model, d_model)

        if use_aoa:
            # Matches OpenNMT MultiHeadedAttention_AOA: Linear(2d, 2d) + GLU, no final_linear
            self.aoa_layer = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GLU(dim=-1))
        else:
            self.final_linear = nn.Linear(d_model, d_model)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        return x.view(bsz, -1, self.heads, self.d_k).transpose(1, 2)

    def _unshape(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        return x.transpose(1, 2).contiguous().view(bsz, -1, self.d_model)

    def forward(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        mask: torch.Tensor | None = None,
        layer_cache: dict[str, torch.Tensor | None] | None = None,
        attn_type: str = "self",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1) Project Q, K, V and update KV-cache during autoregressive decoding
        if layer_cache is not None:
            if attn_type == "self":
                q = self.linear_query(query)
                k = self._shape(self.linear_keys(query))
                v = self._shape(self.linear_values(query))
                if layer_cache["self_keys"] is not None:
                    k = torch.cat((layer_cache["self_keys"], k), dim=2)
                    v = torch.cat((layer_cache["self_values"], v), dim=2)
                layer_cache["self_keys"] = k
                layer_cache["self_values"] = v
            else:
                q = self.linear_query(query)
                if layer_cache["memory_keys"] is None:
                    k = self._shape(self.linear_keys(key))
                    v = self._shape(self.linear_values(value))
                    layer_cache["memory_keys"] = k
                    layer_cache["memory_values"] = v
                else:
                    k = layer_cache["memory_keys"]
                    v = layer_cache["memory_values"]
        else:
            q = self.linear_query(query)
            k = self._shape(self.linear_keys(key))
            v = self._shape(self.linear_values(value))

        # Keep projected query before scaling (matches MultiHeadedAttention_AOA)
        q_heads = self._shape(q)
        q_proj = q

        # 2) Scaled dot-product attention
        scores = torch.matmul(q_heads / math.sqrt(self.d_k), k.transpose(2, 3)).float()
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1), -1e18)

        attn = F.softmax(scores, dim=-1).to(q_heads.dtype)
        context = self._unshape(torch.matmul(attn, v))

        # 3) Output projection: AoA gate for GAC, standard linear for VAC
        if self.use_aoa:
            out = self.aoa_layer(torch.cat([context, q_proj], dim=-1))
        else:
            out = self.final_linear(context)
        return out, attn


class OpenNMTFeedForward(nn.Module):
    """Exact OpenNMT-py 1.1.1 Pre-Norm PositionwiseFeedForward."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.relu(self.w_1(self.layer_norm(x)))) + x


class OpenNMTEncoderLayer(nn.Module):
    """Exact OpenNMT-py 1.1.1 Pre-Norm TransformerEncoderLayer."""

    def __init__(self, d_model: int, heads: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = OpenNMTMultiHeadAttention(d_model, heads, use_aoa=False)
        self.feed_forward = OpenNMTFeedForward(d_model, d_ff)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        normed = self.layer_norm(x)
        ctx, _ = self.self_attn(normed, normed, normed, mask=src_pad_mask, attn_type="self")
        return self.feed_forward(ctx + x)


class OpenNMTDecoderLayer(nn.Module):
    """Exact OpenNMT-py 1.1.1 Pre-Norm TransformerDecoderLayer (VAC or GAC)."""

    def __init__(self, d_model: int, heads: int, d_ff: int, use_aoa: bool) -> None:
        super().__init__()
        self.self_attn = OpenNMTMultiHeadAttention(d_model, heads, use_aoa=False)
        self.context_attn = OpenNMTMultiHeadAttention(d_model, heads, use_aoa=use_aoa)
        self.feed_forward = OpenNMTFeedForward(d_model, d_ff)
        self.layer_norm_1 = nn.LayerNorm(d_model, eps=1e-6)
        self.layer_norm_2 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
        layer_cache: dict[str, torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_1 = self.layer_norm_1(x)
        q, _ = self.self_attn(norm_1, norm_1, norm_1, mask=None, layer_cache=layer_cache, attn_type="self")
        q = q + x

        norm_2 = self.layer_norm_2(q)
        mid, cross_attn = self.context_attn(
            memory, memory, norm_2, mask=src_pad_mask, layer_cache=layer_cache, attn_type="context"
        )
        out = self.feed_forward(mid + q)
        return out, cross_attn


class OpenNMTAutoCoder(nn.Module):
    """Standalone PyTorch 2.x mirror of OpenNMT-py 1.1.1 VAC and GAC checkpoints."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        use_aoa: bool = False,
        max_pe_len: int = 5000,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.use_aoa = use_aoa

        self.src_emb = nn.Embedding(src_vocab_size, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model)
        self.register_buffer("src_pe", torch.zeros(max_pe_len, 1, d_model))
        self.register_buffer("tgt_pe", torch.zeros(max_pe_len, 1, d_model))

        self.enc_layers = nn.ModuleList([OpenNMTEncoderLayer(d_model, heads, d_ff) for _ in range(num_layers)])
        self.enc_norm = nn.LayerNorm(d_model, eps=1e-6)

        self.dec_layers = nn.ModuleList(
            [OpenNMTDecoderLayer(d_model, heads, d_ff, use_aoa=use_aoa) for _ in range(num_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.generator = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src_ids: torch.Tensor, pad_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Scale embeddings by sqrt(d_model) and add saved positional encoding
        x = self.src_emb(src_ids) * math.sqrt(self.d_model)
        x = x + self.src_pe[: src_ids.size(1), 0, :].unsqueeze(0)
        src_pad_mask = src_ids.eq(pad_idx).unsqueeze(1)  # [B, 1, T_src]
        for layer in self.enc_layers:
            x = layer(x, src_pad_mask)
        return self.enc_norm(x), src_pad_mask

    def decode_step(
        self,
        tgt_tok: torch.Tensor,
        step: int,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
        caches: list[dict[str, torch.Tensor | None]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Decode a single autoregressive step using KV-cache
        x = self.tgt_emb(tgt_tok) * math.sqrt(self.d_model)
        x = x + self.tgt_pe[step, 0, :].view(1, 1, -1)
        layer_attns: list[torch.Tensor] = []
        for layer, cache in zip(self.dec_layers, caches):
            x, attn = layer(x, memory, src_pad_mask, layer_cache=cache)
            layer_attns.append(attn)
        log_probs = F.log_softmax(self.generator(self.dec_norm(x)), dim=-1)
        return log_probs.squeeze(1), layer_attns

    def init_caches(self) -> list[dict[str, torch.Tensor | None]]:
        return [
            {"self_keys": None, "self_values": None, "memory_keys": None, "memory_values": None}
            for _ in range(self.num_layers)
        ]


def load_autocoder_from_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[OpenNMTAutoCoder, list[str], list[str]]:
    """Load an OpenNMT VAC or GAC checkpoint into OpenNMTAutoCoder with 100% exact weights."""
    ckpt = load_opennmt_checkpoint(ckpt_path)
    model_sd: dict[str, torch.Tensor] = ckpt["model"]
    gen_sd: dict[str, torch.Tensor] = ckpt["generator"]
    src_itos, tgt_itos = extract_vocabs(ckpt)
    opt = vars(ckpt["opt"]) if hasattr(ckpt["opt"], "__dict__") else dict(ckpt["opt"])

    use_aoa = any("aoa_layer" in k for k in model_sd)
    model = OpenNMTAutoCoder(
        src_vocab_size=len(src_itos),
        tgt_vocab_size=len(tgt_itos),
        d_model=int(opt.get("rnn_size", 512)),
        heads=int(opt.get("heads", 8)),
        num_layers=int(opt.get("layers", 6)),
        d_ff=int(opt.get("transformer_ff", 2048)),
        use_aoa=use_aoa,
        max_pe_len=int(model_sd["encoder.embeddings.make_embedding.pe.pe"].size(0)),
    )

    # Map OpenNMT state_dict keys 1-to-1 to OpenNMTAutoCoder keys
    mapped: dict[str, torch.Tensor] = {
        "src_emb.weight": model_sd["encoder.embeddings.make_embedding.emb_luts.0.weight"],
        "tgt_emb.weight": model_sd["decoder.embeddings.make_embedding.emb_luts.0.weight"],
        "src_pe": model_sd["encoder.embeddings.make_embedding.pe.pe"],
        "tgt_pe": model_sd["decoder.embeddings.make_embedding.pe.pe"],
        "enc_norm.weight": model_sd["encoder.layer_norm.weight"],
        "enc_norm.bias": model_sd["encoder.layer_norm.bias"],
        "dec_norm.weight": model_sd["decoder.layer_norm.weight"],
        "dec_norm.bias": model_sd["decoder.layer_norm.bias"],
        "generator.weight": gen_sd["0.weight"],
        "generator.bias": gen_sd["0.bias"],
    }
    for k, v in model_sd.items():
        if k.startswith("encoder.transformer."):
            mapped[k.replace("encoder.transformer.", "enc_layers.", 1)] = v
        elif k.startswith("decoder.transformer_layers."):
            mapped[k.replace("decoder.transformer_layers.", "dec_layers.", 1)] = v

    # strict=True guarantees zero missing or unexpected parameters
    model.load_state_dict(mapped, strict=True)
    model.to(device).eval()
    return model, src_itos, tgt_itos


@torch.no_grad()
def greedy_decode_batch(
    model: OpenNMTAutoCoder,
    src_ids: torch.Tensor,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    max_len: int = 512,
) -> list[list[int]]:
    """Fast batched greedy decoding with KV-cache."""
    bsz = src_ids.size(0)
    device = src_ids.device
    memory, src_pad_mask = model.encode(src_ids, pad_idx)
    caches = model.init_caches()

    next_tok = torch.full((bsz, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    generated: list[torch.Tensor] = []

    for step in range(max_len):
        log_probs, _ = model.decode_step(next_tok, step, memory, src_pad_mask, caches)
        pred = log_probs.argmax(dim=-1)
        pred = torch.where(finished, torch.full_like(pred, eos_idx), pred)
        generated.append(pred)
        finished = finished | pred.eq(eos_idx)
        if finished.all():
            break
        next_tok = pred.unsqueeze(1)

    seq_tensor = torch.stack(generated, dim=1).tolist()
    results: list[list[int]] = []
    for seq in seq_tensor:
        if eos_idx in seq:
            seq = seq[: seq.index(eos_idx)]
        results.append(seq)
    return results


@torch.no_grad()
def beam_decode_batch(
    model: OpenNMTAutoCoder,
    src_ids: torch.Tensor,
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    beam_size: int = 5,
    max_len: int = 512,
    alpha: float = 0.6,
) -> list[list[int]]:
    """Batched beam search with Wu et al. length penalty: score / ((5 + len) / 6)^alpha."""
    bsz = src_ids.size(0)
    device = src_ids.device
    memory, src_pad_mask = model.encode(src_ids, pad_idx)

    # Expand encoder outputs from [B, ...] to [B * K, ...]
    memory = memory.repeat_interleave(beam_size, dim=0)
    src_pad_mask = src_pad_mask.repeat_interleave(beam_size, dim=0)
    caches = model.init_caches()

    vocab_size = model.generator.out_features
    raw_scores = torch.full((bsz, beam_size), -1e9, device=device)
    raw_scores[:, 0] = 0.0  # Only beam 0 is active at step 0
    lengths = torch.zeros((bsz, beam_size), dtype=torch.float32, device=device)

    alive_seq = torch.full((bsz * beam_size, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros((bsz, beam_size), dtype=torch.bool, device=device)

    for step in range(max_len):
        log_probs, _ = model.decode_step(alive_seq[:, -1:], step, memory, src_pad_mask, caches)
        log_probs = log_probs.view(bsz, beam_size, vocab_size)

        # Keep finished beams unchanged with zero additional log-prob cost
        if finished.any():
            fin_mask = finished.unsqueeze(-1)
            eos_only = torch.full_like(log_probs, -1e9)
            eos_only[:, :, eos_idx] = 0.0
            log_probs = torch.where(fin_mask, eos_only, log_probs)

        cand_raw = raw_scores.unsqueeze(-1) + log_probs  # [B, K, V]
        # Increment sequence length only for unfinished beams
        cand_len = lengths.unsqueeze(-1) + (~finished).float().unsqueeze(-1)
        lp = ((5.0 + cand_len) / 6.0) ** alpha if alpha > 0.0 else 1.0
        cand_norm = cand_raw / lp

        _, top_indices = cand_norm.view(bsz, -1).topk(beam_size, dim=-1)
        beam_ids = top_indices // vocab_size  # [B, K]
        tok_ids = top_indices % vocab_size    # [B, K]

        # Preserve unnormalized cumulative log-probs and lengths for surviving beams
        raw_scores = cand_raw.view(bsz, -1).gather(1, top_indices)
        lengths = cand_len.expand_as(cand_raw).reshape(bsz, -1).gather(1, top_indices)

        # Reorder sequences, finished flags, and KV-caches according to surviving beams
        batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)
        flat_beam_ids = (batch_offsets + beam_ids).view(-1)

        alive_seq = torch.cat([alive_seq.index_select(0, flat_beam_ids), tok_ids.view(-1, 1)], dim=1)
        for cache in caches:
            if cache["self_keys"] is not None:
                cache["self_keys"] = cache["self_keys"].index_select(0, flat_beam_ids)
                cache["self_values"] = cache["self_values"].index_select(0, flat_beam_ids)

        finished = finished.gather(1, beam_ids) | tok_ids.eq(eos_idx)
        if finished.all():
            break

    # Pick the top-1 length-normalized beam (index 0) for each example in the batch
    best_seqs = alive_seq.view(bsz, beam_size, -1)[:, 0, 1:].tolist()
    results: list[list[int]] = []
    for seq in best_seqs:
        if eos_idx in seq:
            seq = seq[: seq.index(eos_idx)]
        results.append(seq)
    return results


def translate_dataset(
    ckpt_path: str | Path,
    test_jsonl: str | Path,
    out_txt: str | Path,
    beam_size: int = 5,
    batch_size: int = 64,
    max_len: int = 512,
    alpha: float = 0.6,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full inference on test.jsonl, measure inference time, and save predictions."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_itos, tgt_itos = load_autocoder_from_checkpoint(ckpt_path, device)

    src_stoi = {tok: idx for idx, tok in enumerate(src_itos)}
    unk_idx = src_stoi["<unk>"]
    pad_idx = src_stoi["<blank>"]
    bos_idx = tgt_itos.index("<s>")
    eos_idx = tgt_itos.index("</s>")

    data = load_jsonl(test_jsonl)
    if limit is not None:
        data = data[:limit]

    # Encode all source descriptions into token IDs
    encoded_src = [[src_stoi.get(tok, unk_idx) for tok in ex["text"]] for ex in data]

    predictions: list[str] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(encoded_src), batch_size), desc=f"Decoding {Path(ckpt_path).stem}"):
        batch = encoded_src[start : start + batch_size]
        max_src = max(len(s) for s in batch)
        src_tensor = torch.full((len(batch), max_src), pad_idx, dtype=torch.long, device=device)
        for i, seq in enumerate(batch):
            src_tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

        if beam_size == 1:
            pred_ids = greedy_decode_batch(model, src_tensor, pad_idx, bos_idx, eos_idx, max_len=max_len)
        else:
            pred_ids = beam_decode_batch(
                model, src_tensor, pad_idx, bos_idx, eos_idx, beam_size=beam_size, max_len=max_len, alpha=alpha
            )

        for seq in pred_ids:
            predictions.append(" ".join(tgt_itos[i] for i in seq))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    out_path = Path(out_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(predictions) + "\n", encoding="utf-8")

    timing = {
        "checkpoint": Path(ckpt_path).name,
        "variant": "GAC" if model.use_aoa else "VAC",
        "device": str(device),
        "beam_size": beam_size,
        "length_penalty_alpha": alpha if beam_size > 1 else 0.0,
        "num_examples": len(predictions),
        "total_time_sec": round(elapsed, 2),
        "ms_per_example": round(1000.0 * elapsed / max(len(predictions), 1), 2),
        "output_file": str(out_path),
    }
    print(
        f"[DONE] {timing['variant']} | {timing['num_examples']} examples in {timing['total_time_sec']}s "
        f"({timing['ms_per_example']} ms/ex) -> {out_path}"
    )

    # Release model memory promptly to avoid OOM across sequential runs
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return timing


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AutoCoder VAC/GAC inference on AlgoLisp test set.")
    parser.add_argument("--ckpt", required=True, help="Path to vac_algolisp.pt or gac_algolisp.pt")
    parser.add_argument("--test-jsonl", required=True, help="Path to test.jsonl(.gz)")
    parser.add_argument("--out-txt", required=True, help="Output file path for predicted LISP programs")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size (1=greedy, 5=OpenNMT default)")
    parser.add_argument("--alpha", type=float, default=0.6, help="Wu et al. length penalty alpha (0=off)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for decoding")
    parser.add_argument("--max-len", type=int, default=512, help="Maximum generated token length")
    parser.add_argument("--limit", type=int, default=None, help="Optional subset limit for quick smoke testing")
    args = parser.parse_args()
    translate_dataset(
        args.ckpt, args.test_jsonl, args.out_txt, args.beam_size, args.batch_size, args.max_len, args.alpha, args.limit
    )


if __name__ == "__main__":
    main()
