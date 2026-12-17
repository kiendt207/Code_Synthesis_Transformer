"""Weight-parity verification: load author's OpenNMT VAC/GAC checkpoints 1-to-1 into our scratch Transformer.

Proves mathematical equivalence (max_abs_diff < 1e-5) between our pure-primitive Transformer
(including explicit Paper Eq. 3 w_info/w_gate and custom LayerNormalization) and the authors'
pretrained OpenNMT-py 1.1.1 checkpoints before spending GPU hours training from scratch.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Allow importing from sibling directories when executed as a standalone script
REPO_ROOT = Path(__file__).resolve().parent.parent
for candidate in (REPO_ROOT / "replication_scratch", REPO_ROOT / "validation" / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from inspect_checkpoints import extract_vocabs, load_opennmt_checkpoint  # type: ignore[import-not-found]
from model import Transformer, build_transformer
from run_inference import load_autocoder_from_checkpoint  # type: ignore[import-not-found]


def load_opennmt_into_scratch(
    ckpt_path: str | Path, device: torch.device
) -> tuple[Transformer, list[str], list[str]]:
    """Map every tensor 1-to-1 from an OpenNMT VAC/GAC checkpoint into our scratch Transformer."""
    ckpt = load_opennmt_checkpoint(ckpt_path)
    model_sd: dict[str, torch.Tensor] = ckpt["model"]
    gen_sd: dict[str, torch.Tensor] = ckpt["generator"]
    src_itos, tgt_itos = extract_vocabs(ckpt)
    opt = vars(ckpt["opt"]) if hasattr(ckpt["opt"], "__dict__") else dict(ckpt["opt"])

    d_model = int(opt.get("rnn_size", 512))
    heads = int(opt.get("heads", 8))
    num_layers = int(opt.get("layers", 6))
    d_ff = int(opt.get("transformer_ff", 2048))
    use_aoa = any("aoa_layer" in k for k in model_sd)
    max_pe_len = int(model_sd["encoder.embeddings.make_embedding.pe.pe"].size(0))
    pad_id = src_itos.index("<blank>") if "<blank>" in src_itos else 1

    model = build_transformer(
        src_vocab_size=len(src_itos),
        tgt_vocab_size=len(tgt_itos),
        src_seq_len=max_pe_len,
        tgt_seq_len=max_pe_len,
        d_model=d_model,
        N=num_layers,
        h=heads,
        dropout=0.0,
        d_ff=d_ff,
        use_aoa=use_aoa,
        pad_id=pad_id,
    )

    # 1. Embeddings, positional encodings, final layer norms, and generator
    mapped: dict[str, torch.Tensor] = {
        "src_embed.embedding.weight": model_sd["encoder.embeddings.make_embedding.emb_luts.0.weight"],
        "tgt_embed.embedding.weight": model_sd["decoder.embeddings.make_embedding.emb_luts.0.weight"],
        # OpenNMT PE has shape [max_len, 1, d_model]; our scratch PE uses [1, max_len, d_model]
        "src_pos.pe": model_sd["encoder.embeddings.make_embedding.pe.pe"].transpose(0, 1).contiguous(),
        "tgt_pos.pe": model_sd["decoder.embeddings.make_embedding.pe.pe"].transpose(0, 1).contiguous(),
        "encoder.norm.alpha": model_sd["encoder.layer_norm.weight"],
        "encoder.norm.bias": model_sd["encoder.layer_norm.bias"],
        "decoder.norm.alpha": model_sd["decoder.layer_norm.weight"],
        "decoder.norm.bias": model_sd["decoder.layer_norm.bias"],
        "projection_layer.proj.weight": gen_sd["0.weight"],
        "projection_layer.proj.bias": gen_sd["0.bias"],
    }

    # 2. Encoder layers
    for i in range(num_layers):
        p_src = f"encoder.transformer.{i}"
        p_dst = f"encoder.layers.{i}"
        mapped[f"{p_dst}.residual_connections.0.norm.alpha"] = model_sd[f"{p_src}.layer_norm.weight"]
        mapped[f"{p_dst}.residual_connections.0.norm.bias"] = model_sd[f"{p_src}.layer_norm.bias"]
        for s_name, d_name in [
            ("linear_query", "w_q"),
            ("linear_keys", "w_k"),
            ("linear_values", "w_v"),
            ("final_linear", "w_o"),
        ]:
            mapped[f"{p_dst}.self_attention.{d_name}.weight"] = model_sd[f"{p_src}.self_attn.{s_name}.weight"]
            mapped[f"{p_dst}.self_attention.{d_name}.bias"] = model_sd[f"{p_src}.self_attn.{s_name}.bias"]

        mapped[f"{p_dst}.residual_connections.1.norm.alpha"] = model_sd[f"{p_src}.feed_forward.layer_norm.weight"]
        mapped[f"{p_dst}.residual_connections.1.norm.bias"] = model_sd[f"{p_src}.feed_forward.layer_norm.bias"]
        mapped[f"{p_dst}.feed_forward.linear_1.weight"] = model_sd[f"{p_src}.feed_forward.w_1.weight"]
        mapped[f"{p_dst}.feed_forward.linear_1.bias"] = model_sd[f"{p_src}.feed_forward.w_1.bias"]
        mapped[f"{p_dst}.feed_forward.linear_2.weight"] = model_sd[f"{p_src}.feed_forward.w_2.weight"]
        mapped[f"{p_dst}.feed_forward.linear_2.bias"] = model_sd[f"{p_src}.feed_forward.w_2.bias"]

    # 3. Decoder layers (splits GAC aoa_layer.0 into explicit w_info and w_gate)
    for i in range(num_layers):
        p_src = f"decoder.transformer_layers.{i}"
        p_dst = f"decoder.layers.{i}"
        mapped[f"{p_dst}.residual_connections.0.norm.alpha"] = model_sd[f"{p_src}.layer_norm_1.weight"]
        mapped[f"{p_dst}.residual_connections.0.norm.bias"] = model_sd[f"{p_src}.layer_norm_1.bias"]
        for s_name, d_name in [
            ("linear_query", "w_q"),
            ("linear_keys", "w_k"),
            ("linear_values", "w_v"),
            ("final_linear", "w_o"),
        ]:
            mapped[f"{p_dst}.self_attention.{d_name}.weight"] = model_sd[f"{p_src}.self_attn.{s_name}.weight"]
            mapped[f"{p_dst}.self_attention.{d_name}.bias"] = model_sd[f"{p_src}.self_attn.{s_name}.bias"]

        mapped[f"{p_dst}.residual_connections.1.norm.alpha"] = model_sd[f"{p_src}.layer_norm_2.weight"]
        mapped[f"{p_dst}.residual_connections.1.norm.bias"] = model_sd[f"{p_src}.layer_norm_2.bias"]
        for s_name, d_name in [("linear_query", "w_q"), ("linear_keys", "w_k"), ("linear_values", "w_v")]:
            mapped[f"{p_dst}.cross_attention.{d_name}.weight"] = model_sd[f"{p_src}.context_attn.{s_name}.weight"]
            mapped[f"{p_dst}.cross_attention.{d_name}.bias"] = model_sd[f"{p_src}.context_attn.{s_name}.bias"]

        if use_aoa:
            aoa_w = model_sd[f"{p_src}.context_attn.aoa_layer.0.weight"]  # [2*d_model, 2*d_model]
            aoa_b = model_sd[f"{p_src}.context_attn.aoa_layer.0.bias"]    # [2*d_model]
            mapped[f"{p_dst}.cross_attention.w_info.weight"] = aoa_w[:d_model].clone()
            mapped[f"{p_dst}.cross_attention.w_info.bias"] = aoa_b[:d_model].clone()
            mapped[f"{p_dst}.cross_attention.w_gate.weight"] = aoa_w[d_model:].clone()
            mapped[f"{p_dst}.cross_attention.w_gate.bias"] = aoa_b[d_model:].clone()
        else:
            mapped[f"{p_dst}.cross_attention.w_o.weight"] = model_sd[f"{p_src}.context_attn.final_linear.weight"]
            mapped[f"{p_dst}.cross_attention.w_o.bias"] = model_sd[f"{p_src}.context_attn.final_linear.bias"]

        mapped[f"{p_dst}.residual_connections.2.norm.alpha"] = model_sd[f"{p_src}.feed_forward.layer_norm.weight"]
        mapped[f"{p_dst}.residual_connections.2.norm.bias"] = model_sd[f"{p_src}.feed_forward.layer_norm.bias"]
        mapped[f"{p_dst}.feed_forward.linear_1.weight"] = model_sd[f"{p_src}.feed_forward.w_1.weight"]
        mapped[f"{p_dst}.feed_forward.linear_1.bias"] = model_sd[f"{p_src}.feed_forward.w_1.bias"]
        mapped[f"{p_dst}.feed_forward.linear_2.weight"] = model_sd[f"{p_src}.feed_forward.w_2.weight"]
        mapped[f"{p_dst}.feed_forward.linear_2.bias"] = model_sd[f"{p_src}.feed_forward.w_2.bias"]

    model.load_state_dict(mapped, strict=True)
    return model.to(device).eval(), src_itos, tgt_itos


@torch.no_grad()
def verify_weight_parity(ckpt_path: str | Path, tolerance: float = 1e-5) -> float:
    """Compare log-probabilities step-by-step between OpenNMTAutoCoder and our scratch Transformer."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_model, src_itos, tgt_itos = load_autocoder_from_checkpoint(ckpt_path, device)
    scratch_model, _, _ = load_opennmt_into_scratch(ckpt_path, device)

    src_stoi = {t: i for i, t in enumerate(src_itos)}
    tgt_stoi = {t: i for i, t in enumerate(tgt_itos)}
    pad_idx = src_stoi.get("<blank>", 1)
    bos_idx = tgt_stoi.get("<s>", 2)
    eos_idx = tgt_stoi.get("</s>", 3)

    probes = [
        ["consider", "a", "number", "a", ",", "compute", "individual", "digits", "of", "a"],
        ["given", "an", "array", "of", "numbers", "a", ",", "find", "odd", "elements", "of", "a", "in", "reverse"],
    ]
    max_src = max(len(p) for p in probes)
    src_ids = torch.full((len(probes), max_src), pad_idx, dtype=torch.long, device=device)
    for row, toks in enumerate(probes):
        ids = [src_stoi.get(t, 0) for t in toks]
        src_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    ref_mem, ref_pad_mask = ref_model.encode(src_ids, pad_idx)
    scratch_src_mask = src_ids.ne(pad_idx).unsqueeze(1).unsqueeze(2)
    scratch_mem = scratch_model.encode(src_ids, scratch_src_mask)
    enc_diff = (ref_mem - scratch_mem).abs().max().item()

    ref_caches = ref_model.init_caches()
    scratch_caches = scratch_model.init_caches()
    cur_tok = torch.full((len(probes), 1), bos_idx, dtype=torch.long, device=device)

    max_logprob_diff = 0.0
    decoded_ref: list[list[int]] = [[] for _ in probes]
    decoded_scratch: list[list[int]] = [[] for _ in probes]

    for step in range(32):
        ref_lp, _ = ref_model.decode_step(cur_tok, step, ref_mem, ref_pad_mask, ref_caches)
        scratch_logits = scratch_model.decode_step(scratch_mem, scratch_src_mask, cur_tok, step, scratch_caches)
        scratch_lp = F.log_softmax(scratch_logits, dim=-1)

        step_diff = (ref_lp - scratch_lp).abs().max().item()
        max_logprob_diff = max(max_logprob_diff, step_diff)

        ref_next = ref_lp.argmax(dim=-1)
        scratch_next = scratch_lp.argmax(dim=-1)
        for i in range(len(probes)):
            decoded_ref[i].append(int(ref_next[i].item()))
            decoded_scratch[i].append(int(scratch_next[i].item()))
        cur_tok = ref_next.unsqueeze(1)
        if all(eos_idx in seq for seq in decoded_ref):
            break

    print(f"[PARITY] Checkpoint     : {Path(ckpt_path).name} ({scratch_model.variant.upper()})")
    print(f"         Encoder diff   : {enc_diff:.2e}")
    print(f"         Log-prob diff  : {max_logprob_diff:.2e} (tolerance={tolerance:.0e})")
    for i, toks in enumerate(probes):
        ref_str = " ".join(tgt_itos[idx] for idx in decoded_ref[i][: decoded_ref[i].index(eos_idx)] if idx != eos_idx) if eos_idx in decoded_ref[i] else ""
        scr_str = " ".join(tgt_itos[idx] for idx in decoded_scratch[i][: decoded_scratch[i].index(eos_idx)] if idx != eos_idx) if eos_idx in decoded_scratch[i] else ""
        print(f"         Probe {i} Ref    : {ref_str}")
        print(f"         Probe {i} Scratch: {scr_str}")
        assert decoded_ref[i] == decoded_scratch[i], f"Decoded token mismatch on probe {i}!"

    assert enc_diff < tolerance and max_logprob_diff < tolerance, (
        f"Weight parity failed: enc_diff={enc_diff:.2e}, logprob_diff={max_logprob_diff:.2e}"
    )
    print(f"[PASS] 100% Weight-Parity verified for {scratch_model.variant.upper()}!")
    return max_logprob_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 1-to-1 weight parity against OpenNMT VAC/GAC checkpoints.")
    parser.add_argument("--ckpt", required=True, help="Path to vac_algolisp.pt or gac_algolisp.pt")
    parser.add_argument("--tol", type=float, default=1e-5, help="Max allowed absolute difference")
    args = parser.parse_args()
    verify_weight_parity(args.ckpt, tolerance=args.tol)


if __name__ == "__main__":
    main()
