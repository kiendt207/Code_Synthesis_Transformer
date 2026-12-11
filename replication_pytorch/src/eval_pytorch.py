"""Inference, AlgoLisp execution evaluation, and Fig 2 attention heatmap for PyTorch nn.Transformer models."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import BOS_ID, EOS_ID, PAD_ID, Vocab, find_split_file, flatten, load_jsonl
from model_pytorch import AutoCoderDecoderLayerLib, AutoCoderPyTorchLib


def load_trained_model(
    ckpt_path: str | Path, device: torch.device
) -> tuple[AutoCoderPyTorchLib, Vocab, Vocab, dict[str, Any]]:
    """Load trained PyTorch-library AutoCoder checkpoint and its vocabularies."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    src_vocab = Vocab(ckpt["vocab"]["src_itos"])
    tgt_vocab = Vocab(ckpt["vocab"]["tgt_itos"])

    model = AutoCoderPyTorchLib(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=int(cfg["d_model"]),
        nhead=int(cfg["nhead"]),
        num_encoder_layers=int(cfg["num_layers"]),
        num_decoder_layers=int(cfg["num_layers"]),
        dim_feedforward=int(cfg["d_ff"]),
        dropout=float(cfg["dropout"]),
        use_aoa=bool(cfg["use_aoa"]),
        pad_id=PAD_ID,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, src_vocab, tgt_vocab, cfg


@torch.no_grad()
def greedy_decode_lib(model: AutoCoderPyTorchLib, src_ids: torch.Tensor, max_len: int = 512) -> list[list[int]]:
    """Batched greedy decoding using model.encode() once and iterative model.decode()."""
    bsz, device = src_ids.size(0), src_ids.device
    src_pad_mask = src_ids.eq(PAD_ID)
    memory = model.encode(src_ids, src_pad_mask)

    ys = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    for _ in range(max_len):
        t = ys.size(1)
        tgt_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=device), diagonal=1)
        logits = model.decode(ys, memory, tgt_mask, memory_key_padding_mask=src_pad_mask)
        next_tok = logits[:, -1, :].argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished = finished | next_tok.eq(EOS_ID)
        if finished.all():
            break

    seqs = ys[:, 1:].tolist()
    return [s[: s.index(EOS_ID)] if EOS_ID in s else s for s in seqs]


@torch.no_grad()
def beam_decode_lib(
    model: AutoCoderPyTorchLib,
    src_ids: torch.Tensor,
    beam_size: int = 5,
    max_len: int = 512,
    alpha: float = 0.6,
) -> list[list[int]]:
    """Batched length-normalized beam search for PyTorch nn.Transformer models."""
    bsz, device = src_ids.size(0), src_ids.device
    src_pad_mask = src_ids.eq(PAD_ID)
    memory = model.encode(src_ids, src_pad_mask)

    memory = memory.repeat_interleave(beam_size, dim=0)
    src_pad_mask = src_pad_mask.repeat_interleave(beam_size, dim=0)
    vocab_size = model.generator.out_features

    raw_scores = torch.full((bsz, beam_size), -1e9, device=device)
    raw_scores[:, 0] = 0.0
    lengths = torch.zeros((bsz, beam_size), dtype=torch.float32, device=device)
    alive_seq = torch.full((bsz * beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros((bsz, beam_size), dtype=torch.bool, device=device)

    for _ in range(max_len):
        t = alive_seq.size(1)
        tgt_mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=device), diagonal=1)
        logits = model.decode(alive_seq, memory, tgt_mask, memory_key_padding_mask=src_pad_mask)
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1).view(bsz, beam_size, vocab_size)

        if finished.any():
            eos_only = torch.full_like(log_probs, -1e9)
            eos_only[:, :, EOS_ID] = 0.0
            log_probs = torch.where(finished.unsqueeze(-1), eos_only, log_probs)

        cand_raw = raw_scores.unsqueeze(-1) + log_probs
        cand_len = lengths.unsqueeze(-1) + (~finished).float().unsqueeze(-1)
        lp = ((5.0 + cand_len) / 6.0) ** alpha if alpha > 0.0 else 1.0
        _, top_idx = (cand_raw / lp).view(bsz, -1).topk(beam_size, dim=-1)

        beam_ids = top_idx // vocab_size
        tok_ids = top_idx % vocab_size
        raw_scores = cand_raw.view(bsz, -1).gather(1, top_idx)
        lengths = cand_len.expand_as(cand_raw).reshape(bsz, -1).gather(1, top_idx)

        offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)
        flat_beams = (offsets + beam_ids).view(-1)
        alive_seq = torch.cat([alive_seq.index_select(0, flat_beams), tok_ids.view(-1, 1)], dim=1)

        finished = finished.gather(1, beam_ids) | tok_ids.eq(EOS_ID)
        if finished.all():
            break

    best_seqs = alive_seq.view(bsz, beam_size, -1)[:, 0, 1:].tolist()
    return [s[: s.index(EOS_ID)] if EOS_ID in s else s for s in best_seqs]


def run_inference_lib(
    ckpt_path: str | Path,
    test_jsonl: str | Path,
    out_txt: str | Path,
    beam_size: int = 5,
    alpha: float = 0.6,
    batch_size: int = 64,
    max_len: int = 512,
    limit: int | None = None,
) -> dict[str, Any]:
    """Decode AlgoLisp test set, measure inference time, and write predictions to disk."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, cfg = load_trained_model(ckpt_path, device)
    data = load_jsonl(test_jsonl)
    if limit is not None:
        data = data[:limit]

    encoded_src = [src_vocab.encode(ex["text"], add_bos_eos=False) for ex in data]
    preds: list[str] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(encoded_src), batch_size), desc=f"Decoding {cfg['variant'].upper()}"):
        batch = encoded_src[start : start + batch_size]
        max_src = max(len(s) for s in batch)
        src_t = torch.full((len(batch), max_src), PAD_ID, dtype=torch.long, device=device)
        for i, seq in enumerate(batch):
            src_t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

        if beam_size == 1:
            pred_ids = greedy_decode_lib(model, src_t, max_len=max_len)
        else:
            pred_ids = beam_decode_lib(model, src_t, beam_size=beam_size, max_len=max_len, alpha=alpha)

        for seq in pred_ids:
            preds.append(" ".join(tgt_vocab.decode(seq)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    out_path = Path(out_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(preds) + "\n", encoding="utf-8")

    timing = {
        "variant": cfg["variant"].upper(),
        "beam_size": beam_size,
        "alpha": alpha if beam_size > 1 else 0.0,
        "num_examples": len(preds),
        "total_time_sec": round(elapsed, 2),
        "ms_per_example": round(1000.0 * elapsed / max(len(preds), 1), 2),
        "output_file": str(out_path),
    }
    print(
        f"[DONE] {timing['variant']} | {timing['num_examples']} examples in "
        f"{timing['total_time_sec']}s ({timing['ms_per_example']} ms/ex)"
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return timing


def evaluate_algolisp_predictions(
    pred_txt: str | Path,
    test_jsonl: str | Path,
    orig_dir: str | Path,
    limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run AlgoLisp executor once per unique program and return (paper_matched, strict_full) metrics."""
    orig_path = str(Path(orig_dir).resolve())
    if orig_path not in sys.path:
        sys.path.insert(0, orig_path)
    from evaluation import bleu, executor  # type: ignore[import-not-found]

    data = load_jsonl(test_jsonl)
    with open(pred_txt, "r", encoding="utf-8") as f:
        preds = [line.strip().split() for line in f]

    n = min(len(data), len(preds))
    if limit is not None:
        n = min(n, limit)
    data, preds = data[:n], preds[:n]
    ground_truth = [flatten(ex["short_tree"]) for ex in data]
    schemas = [list(ex["args"].items()) for ex in data]

    def _new_bucket(mode: str) -> dict[str, Any]:
        return {
            "mode": mode, "programs_num": 0, "tests_num": 0, "correct_num": 0,
            "exact_match_num": 0, "almost_correct_num": 0, "syntax_err_num": 0,
            "runtime_err_num": 0, "bleu_sum": 0.0, "sdc_examples": [],
        }

    def _update(b: dict[str, Any], idx: int, pred_toks: list[str], st: tuple[int, int, int, int]) -> None:
        t_exec, t_pass, syn_err, run_err = st
        is_exact = pred_toks == ground_truth[idx]
        is_correct = int(t_exec > 0 and t_exec == t_pass)
        is_almost = int(is_correct != 0 or (t_exec > 1 and (t_pass / t_exec) >= 0.5))
        try:
            b_score = float(bleu.compute_bleu([ground_truth[idx]], [pred_toks]).item())
        except ZeroDivisionError:
            b_score = 0.0

        b["programs_num"] += 1
        b["tests_num"] += t_exec
        b["correct_num"] += is_correct
        b["exact_match_num"] += int(is_exact)
        b["almost_correct_num"] += is_almost
        b["syntax_err_num"] += syn_err
        b["runtime_err_num"] += run_err
        b["bleu_sum"] += b_score
        if is_correct and not is_exact and len(b["sdc_examples"]) < 10:
            b["sdc_examples"].append({
                "index": idx,
                "description": " ".join(data[idx]["text"]),
                "ground_truth": " ".join(ground_truth[idx]),
                "predicted": " ".join(pred_toks),
            })

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        p, t = b["programs_num"], b["tests_num"]
        return {
            "mode": b["mode"],
            "programs_evaluated": p,
            "accuracy": b["correct_num"] / p if p else 0.0,
            "exact_match_accuracy": b["exact_match_num"] / p if p else 0.0,
            "50p_accuracy": b["almost_correct_num"] / p if p else 0.0,
            "correct_program_num": b["correct_num"],
            "exact_code_match_num": b["exact_match_num"],
            "sdc": b["correct_num"] - b["exact_match_num"],
            "almost_correct_only": b["almost_correct_num"] - b["correct_num"],
            "syntax_error_freq": b["syntax_err_num"] / t if t else 0.0,
            "runtime_exception_freq": b["runtime_err_num"] / t if t else 0.0,
            "bleu_reference": b["bleu_sum"] / p if p else 0.0,
            "sdc_examples": b["sdc_examples"],
        }

    paper_b, strict_b = _new_bucket("paper_matched"), _new_bucket("strict_full")
    for i in tqdm(range(n), desc=f"Evaluating {Path(pred_txt).name}"):
        gt_s = executor.evaluate_code(ground_truth[i] + [")"] * 10, schemas[i], data[i]["tests"], executor.get_executor())
        gt_tuple = (gt_s["tests-executed"], gt_s["tests-passed"], gt_s["syntax-error"], gt_s["runtime-exception"])
        gt_valid = gt_tuple[0] > 0 and gt_tuple[0] == gt_tuple[1]

        if preds[i] == ground_truth[i]:
            pred_tuple = gt_tuple
        else:
            ps = executor.evaluate_code(preds[i] + [")"] * 10, schemas[i], data[i]["tests"], executor.get_executor())
            pred_tuple = (ps["tests-executed"], ps["tests-passed"], ps["syntax-error"], ps["runtime-exception"])

        _update(strict_b, i, preds[i], pred_tuple)
        if gt_valid:
            _update(paper_b, i, preds[i], pred_tuple)
        if (i + 1) % 500 == 0:
            gc.collect()

    gc.collect()
    return _finalize(paper_b), _finalize(strict_b)


@torch.no_grad()
def plot_layer4_attention_lib(
    ckpt_path: str | Path,
    save_path: str | Path,
    tokens: list[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Extract and plot Decoder Layer-4 avg cross-attention heatmap (Paper Fig 2)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, cfg = load_trained_model(ckpt_path, device)
    tokens = tokens or ["consider", "a", "number", "a", ",", "compute", "individual", "digits", "of", "a"]

    src_ids = torch.tensor([src_vocab.encode(tokens)], dtype=torch.long, device=device)
    pred_ids = greedy_decode_lib(model, src_ids, max_len=64)[0]
    out_tokens = tgt_vocab.decode(pred_ids)

    model.set_capture_attn(True)
    tgt_in = torch.tensor([[BOS_ID] + pred_ids], dtype=torch.long, device=device)
    tgt_mask = torch.triu(torch.ones((tgt_in.size(1), tgt_in.size(1)), dtype=torch.bool, device=device), diagonal=1)
    _ = model(src_ids, tgt_in, tgt_mask, src_ids.eq(PAD_ID), tgt_in.eq(PAD_ID))
    layer4 = model.decoder.layers[3]
    assert isinstance(layer4, AutoCoderDecoderLayerLib) and layer4.last_cross_attn is not None
    attn_mat = layer4.last_cross_attn[0, :, : len(out_tokens), :].mean(dim=0).cpu().numpy()
    model.set_capture_attn(False)

    plt.figure(figsize=(8, 4.5))
    sns.heatmap(attn_mat, cmap="YlGnBu", xticklabels=tokens, yticklabels=out_tokens, annot=True, fmt=".2f")
    plt.title(f"PyTorch Lib {cfg['variant'].upper()} — Decoder Layer 4 Avg Cross-Attention")
    plt.xlabel("Input Tokens")
    plt.ylabel("Output Tokens")
    plt.xticks(rotation=40)
    plt.yticks(rotation=0)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return out_tokens, attn_mat


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PyTorch nn.Transformer VAC/GAC model.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--orig-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    test_jsonl = find_split_file(args.data_dir, "test")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.ckpt).stem
    out_txt = results_dir / f"{stem}_pred_beam{args.beam_size}.txt"

    timing = run_inference_lib(
        args.ckpt, test_jsonl, out_txt, beam_size=args.beam_size, alpha=args.alpha,
        batch_size=args.batch_size, limit=args.limit,
    )
    paper_m, strict_m = evaluate_algolisp_predictions(out_txt, test_jsonl, args.orig_dir, limit=args.limit)
    plot_layer4_attention_lib(args.ckpt, results_dir / f"fig2_{stem}.png")

    summary = {"timing": timing, "paper_matched": paper_m, "strict_full": strict_m}
    (results_dir / f"metrics_{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in paper_m.items() if k != "sdc_examples"}, indent=2))


if __name__ == "__main__":
    main()
