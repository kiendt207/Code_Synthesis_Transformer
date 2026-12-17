"""Fast KV-cached evaluation of from-scratch AutoCoder (VAC/GAC): AlgoLisp execution, Fig 2 heatmap & b<->d swap."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset import BOS_ID, EOS_ID, PAD_ID, Vocab, find_split_file, flatten, load_jsonl, make_src_mask, make_tgt_mask
from model import DecoderBlock, Transformer, build_transformer


def load_scratch_checkpoint(
    ckpt_path: str | Path, device: torch.device
) -> tuple[Transformer, Vocab, Vocab, dict[str, Any]]:
    """Reload a trained scratch VAC/GAC checkpoint along with its vocabularies and config."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    src_vocab = Vocab(ckpt["vocab"]["src_itos"])
    tgt_vocab = Vocab(ckpt["vocab"]["tgt_itos"])

    model = build_transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        src_seq_len=int(cfg.get("max_seq_len", 1024)),
        tgt_seq_len=int(cfg.get("max_seq_len", 1024)),
        d_model=int(cfg["d_model"]),
        N=int(cfg["N"]),
        h=int(cfg["h"]),
        dropout=float(cfg["dropout"]),
        d_ff=int(cfg["d_ff"]),
        use_aoa=bool(cfg["use_aoa"]),
        pad_id=PAD_ID,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval(), src_vocab, tgt_vocab, cfg


@torch.no_grad()
def greedy_decode_kv(model: Transformer, src_ids: torch.Tensor, max_len: int = 512) -> list[list[int]]:
    """Fast batched greedy decoding with full KV-cache (FP16-safe under autocast)."""
    bsz, device = src_ids.size(0), src_ids.device
    use_amp = device.type == "cuda"
    src_mask = make_src_mask(src_ids)

    with torch.amp.autocast("cuda", enabled=use_amp):
        memory = model.encode(src_ids, src_mask)

    caches = model.init_caches()
    cur_tok = torch.full((bsz, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)
    generated: list[torch.Tensor] = []

    for step in range(max_len):
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model.decode_step(memory, src_mask, cur_tok, step=step, caches=caches)
        next_tok = logits.float().argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
        generated.append(next_tok)
        finished = finished | next_tok.eq(EOS_ID)
        if finished.all():
            break
        cur_tok = next_tok.unsqueeze(1)

    seqs = torch.stack(generated, dim=1).tolist()
    return [s[: s.index(EOS_ID)] if EOS_ID in s else s for s in seqs]


@torch.no_grad()
def beam_decode_kv(
    model: Transformer,
    src_ids: torch.Tensor,
    beam_size: int = 5,
    max_len: int = 512,
    alpha: float = 0.6,
) -> list[list[int]]:
    """Fast batched Wu et al. length-normalized Beam Search with KV-Cache beam reordering."""
    bsz, device = src_ids.size(0), src_ids.device
    use_amp = device.type == "cuda"
    src_mask = make_src_mask(src_ids)

    with torch.amp.autocast("cuda", enabled=use_amp):
        memory = model.encode(src_ids, src_mask)

    memory = memory.repeat_interleave(beam_size, dim=0)
    src_mask = src_mask.repeat_interleave(beam_size, dim=0)
    vocab_size = model.projection_layer.proj.out_features

    caches = model.init_caches()
    raw_scores = torch.full((bsz, beam_size), -1e9, dtype=torch.float32, device=device)
    raw_scores[:, 0] = 0.0
    lengths = torch.zeros((bsz, beam_size), dtype=torch.float32, device=device)
    finished = torch.zeros((bsz, beam_size), dtype=torch.bool, device=device)

    alive_seq = torch.full((bsz * beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    cur_tok = alive_seq.clone()
    batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)

    for step in range(max_len):
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model.decode_step(memory, src_mask, cur_tok, step=step, caches=caches)
        # Convert to FP32 before log_softmax and -1e9 masking to avoid FP16 overflow
        log_probs = F.log_softmax(logits.float(), dim=-1).view(bsz, beam_size, vocab_size)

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

        flat_beams = (batch_offsets + beam_ids).view(-1)
        # Reorder self-attention KV-cache rows so each surviving beam keeps its own history
        for cache in caches:
            if cache["self_keys"] is not None and cache["self_values"] is not None:
                cache["self_keys"] = cache["self_keys"].index_select(0, flat_beams)
                cache["self_values"] = cache["self_values"].index_select(0, flat_beams)

        alive_seq = torch.cat([alive_seq.index_select(0, flat_beams), tok_ids.view(-1, 1)], dim=1)
        cur_tok = tok_ids.view(-1, 1)
        finished = finished.gather(1, beam_ids) | tok_ids.eq(EOS_ID)
        if finished.all():
            break

    best_seqs = alive_seq.view(bsz, beam_size, -1)[:, 0, 1:].tolist()
    return [s[: s.index(EOS_ID)] if EOS_ID in s else s for s in best_seqs]


def _import_algolisp_eval(orig_dir: str | Path) -> tuple[Any, Any]:
    """Locate executor.py anywhere inside orig_dir (handles Kaggle flattened or nested datasets)."""
    matches = list(Path(orig_dir).rglob("executor.py"))
    if not matches:
        raise FileNotFoundError(f"Cannot find executor.py under {orig_dir}. Check --orig-dir path!")
    exec_dir = matches[0].parent
    if exec_dir.name == "evaluation":
        pkg_parent = str(exec_dir.parent.resolve())
    else:
        pkg_root = Path("/tmp/algolisp_eval_pkg")
        pkg_root.mkdir(parents=True, exist_ok=True)
        link_dir = pkg_root / "evaluation"
        if link_dir.exists() or link_dir.is_symlink():
            link_dir.unlink()
        link_dir.symlink_to(exec_dir.resolve())
        pkg_parent = str(pkg_root)
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)
    from evaluation import bleu, executor  # type: ignore[import-not-found]

    return bleu, executor


def decode_dataset(
    model: Transformer,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    token_lists: list[list[str]],
    device: torch.device,
    beam_size: int = 5,
    alpha: float = 0.6,
    batch_size: int = 64,
    desc: str = "Decoding",
) -> tuple[list[str], float]:
    """Length-sorted batched KV-cached decoding, restored to original dataset order."""
    encoded = [src_vocab.encode(toks) for toks in token_lists]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    preds = [""] * len(encoded)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(order), batch_size), desc=desc):
        batch_idx = order[start : start + batch_size]
        batch = [encoded[i] for i in batch_idx]
        max_src = max(len(s) for s in batch)
        src_t = torch.full((len(batch), max_src), PAD_ID, dtype=torch.long, device=device)
        for row, seq in enumerate(batch):
            src_t[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        pred_ids = (
            greedy_decode_kv(model, src_t)
            if beam_size == 1
            else beam_decode_kv(model, src_t, beam_size=beam_size, alpha=alpha)
        )
        for orig_i, seq in zip(batch_idx, pred_ids):
            preds[orig_i] = " ".join(tgt_vocab.decode(seq))

    if device.type == "cuda":
        torch.cuda.synchronize()
    return preds, time.perf_counter() - t0


@torch.no_grad()
def plot_layer4_attention_scratch(
    model: Transformer,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    save_path: Path,
    device: torch.device,
    tokens: list[str] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Extract and plot Decoder Layer-4 avg cross-attention heatmap (Paper Figure 2)."""
    tokens = tokens or ["consider", "a", "number", "a", ",", "compute", "individual", "digits", "of", "a"]
    src_ids = torch.tensor([src_vocab.encode(tokens)], dtype=torch.long, device=device)
    pred_ids = greedy_decode_kv(model, src_ids, max_len=64)[0]
    out_tokens = tgt_vocab.decode(pred_ids)

    model.set_capture_attn(True)
    tgt_in = torch.tensor([[BOS_ID] + pred_ids], dtype=torch.long, device=device)
    _ = model(src_ids, tgt_in, make_src_mask(src_ids), make_tgt_mask(tgt_in))
    layer4 = model.decoder.layers[3]
    assert isinstance(layer4, DecoderBlock) and layer4.cross_attention.last_attn_weights is not None
    # Shape: [1, H, L_tgt, L_src] -> average across 8 heads -> [len(out_tokens), L_src]
    attn_mat = layer4.cross_attention.last_attn_weights[0, :, : len(out_tokens), :].mean(dim=0).cpu().numpy()
    model.set_capture_attn(False)

    plt.figure(figsize=(8.5, 4.5))
    sns.heatmap(attn_mat, cmap="YlGnBu", xticklabels=tokens, yticklabels=out_tokens, annot=True, fmt=".2f")
    plt.title(f"Scratch {model.variant.upper()} — Decoder Layer 4 Avg Cross-Attention")
    plt.xlabel("Input Tokens")
    plt.ylabel("Output Tokens")
    plt.xticks(rotation=40)
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    return out_tokens, attn_mat


def _swap_bd_tokens(tokens: list[str]) -> list[str]:
    return ["d" if t == "b" else ("b" if t == "d" else t) for t in tokens]


def run_qualitative_probes(
    model: Transformer,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    test_data: list[dict[str, Any]],
    executor_mod: Any,
    device: torch.device,
    swap_samples: int = 300,
) -> dict[str, Any]:
    """Run Paper Sec 3.3 probes (a->b, minimal prompt) and systematic b<->d adversarial variable-swap."""
    probes = {
        "orig_a": ["consider", "a", "number", "a", ",", "compute", "individual", "digits", "of", "a"],
        "swap_to_b": ["consider", "a", "number", "b", ",", "compute", "individual", "digits", "of", "b"],
        "minimal_a": ["compute", "digits", "of", "a"],
    }
    probe_outputs: dict[str, str] = {}
    for name, toks in probes.items():
        src_t = torch.tensor([src_vocab.encode(toks)], dtype=torch.long, device=device)
        pred_ids = greedy_decode_kv(model, src_t, max_len=64)[0]
        probe_outputs[name] = " ".join(tgt_vocab.decode(pred_ids))

    # Select test examples containing both 'b' and 'd' in args and prompt text
    bd_examples = [
        ex for ex in test_data
        if "b" in ex["args"] and "d" in ex["args"] and "b" in ex["text"] and "d" in ex["text"]
    ][:swap_samples]

    if not bd_examples:
        return {"probes": probe_outputs, "bd_swap": {"evaluated": 0}}

    orig_preds, _ = decode_dataset(
        model, src_vocab, tgt_vocab, [ex["text"] for ex in bd_examples],
        device=device, beam_size=1, batch_size=64, desc="Swap probe (orig)",
    )
    swap_preds, _ = decode_dataset(
        model, src_vocab, tgt_vocab, [_swap_bd_tokens(ex["text"]) for ex in bd_examples],
        device=device, beam_size=1, batch_size=64, desc="Swap probe (b<->d)",
    )

    orig_ok = swap_ok = unchanged_when_orig_ok = 0
    for ex, op, sp in zip(bd_examples, orig_preds, swap_preds):
        orig_schema = list(ex["args"].items())
        s_orig = executor_mod.evaluate_code(op.split() + [")"] * 10, orig_schema, ex["tests"], executor_mod.get_executor())
        is_orig_ok = s_orig["tests-executed"] > 0 and s_orig["tests-executed"] == s_orig["tests-passed"]
        orig_ok += int(is_orig_ok)

        # Swap 'b' <-> 'd' in both schema and every test case's input dict
        swap_schema = [("d" if k == "b" else ("b" if k == "d" else k), v) for k, v in orig_schema]
        swap_tests = []
        for t in ex["tests"]:
            new_inp = {("d" if k == "b" else ("b" if k == "d" else k)): v for k, v in t["input"].items()}
            swap_tests.append({"input": new_inp, "output": t["output"]})
        s_swap = executor_mod.evaluate_code(sp.split() + [")"] * 10, swap_schema, swap_tests, executor_mod.get_executor())
        is_swap_ok = s_swap["tests-executed"] > 0 and s_swap["tests-executed"] == s_swap["tests-passed"]
        swap_ok += int(is_swap_ok)
        if is_orig_ok and op == sp:
            unchanged_when_orig_ok += 1

    n_bd = len(bd_examples)
    orig_acc = orig_ok / n_bd
    swap_acc = swap_ok / n_bd
    return {
        "probes": probe_outputs,
        "bd_swap": {
            "evaluated": n_bd,
            "orig_accuracy": orig_acc,
            "swapped_accuracy": swap_acc,
            "accuracy_drop": orig_acc - swap_acc,
            "unchanged_output_rate": unchanged_when_orig_ok / max(orig_ok, 1),
        },
    }


def evaluate_scratch(
    ckpt_path: str | Path,
    data_dir: str | Path,
    orig_dir: str | Path,
    results_dir: str | Path,
    beam_size: int = 5,
    alpha: float = 0.6,
    batch_size: int = 64,
    swap_samples: int = 300,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full KV-cached decoding, AlgoLisp execution, Fig 2 heatmap, and b<->d adversarial test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, cfg = load_scratch_checkpoint(ckpt_path, device)
    test_data = load_jsonl(find_split_file(data_dir, "test"))[:limit]
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    variant = cfg["variant"]

    out_txt = results_dir / f"scratch_{variant}_pred_beam{beam_size}.txt"
    preds, elapsed = decode_dataset(
        model, src_vocab, tgt_vocab, [ex["text"] for ex in test_data],
        device=device, beam_size=beam_size, alpha=alpha, batch_size=batch_size,
        desc=f"Decoding Scratch {variant.upper()}",
    )
    out_txt.write_text("\n".join(preds) + "\n", encoding="utf-8")
    timing = {
        "variant": f"SCRATCH_{variant.upper()}",
        "beam_size": beam_size,
        "alpha": alpha,
        "total_time_sec": round(elapsed, 2),
        "ms_per_example": round(1000.0 * elapsed / max(len(preds), 1), 2),
    }
    print(f"[INFERENCE] {timing}")

    # Plot Figure 2 Layer-4 cross-attention heatmap
    fig2_out, _ = plot_layer4_attention_scratch(
        model, src_vocab, tgt_vocab, results_dir / f"fig2_scratch_{variant}.png", device
    )
    print(f"[FIG 2] Generated: {' '.join(fig2_out)}")

    bleu_mod, executor_mod = _import_algolisp_eval(orig_dir)
    qualitative = run_qualitative_probes(
        model, src_vocab, tgt_vocab, test_data, executor_mod, device, swap_samples=swap_samples
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gt_list = [flatten(ex["short_tree"]) for ex in test_data]
    schemas = [list(ex["args"].items()) for ex in test_data]
    pred_toks_list = [p.split() for p in preds]

    gt_cache: list[tuple[int, int, int, int]] = []
    pred_cache: list[tuple[int, int, int, int]] = []
    valid_idx: list[int] = []

    for i in tqdm(range(len(test_data)), desc=f"Executing Scratch {variant.upper()}"):
        gs = executor_mod.evaluate_code(gt_list[i] + [")"] * 10, schemas[i], test_data[i]["tests"], executor_mod.get_executor())
        gt_t = (gs["tests-executed"], gs["tests-passed"], gs["syntax-error"], gs["runtime-exception"])
        gt_cache.append(gt_t)
        if gt_t[0] > 0 and gt_t[0] == gt_t[1]:
            valid_idx.append(i)

        if pred_toks_list[i] == gt_list[i]:
            pred_cache.append(gt_t)
        else:
            ps = executor_mod.evaluate_code(pred_toks_list[i] + [")"] * 10, schemas[i], test_data[i]["tests"], executor_mod.get_executor())
            pred_cache.append((ps["tests-executed"], ps["tests-passed"], ps["syntax-error"], ps["runtime-exception"]))
        if (i + 1) % 500 == 0:
            gc.collect()

    def _summarize(indices: list[int], mode: str) -> dict[str, Any]:
        p_num = len(indices)
        t_num = c_num = em_num = ac_num = syn_num = run_num = 0
        bleu_sum = 0.0
        sdc_examples: list[dict[str, Any]] = []
        for i in indices:
            te, tp, se, re = pred_cache[i]
            is_em = pred_toks_list[i] == gt_list[i]
            is_c = int(te > 0 and te == tp)
            is_ac = int(is_c != 0 or (te > 1 and (tp / te) >= 0.5))
            try:
                b_score = float(bleu_mod.compute_bleu([gt_list[i]], [pred_toks_list[i]]).item())
            except ZeroDivisionError:
                b_score = 0.0
            t_num += te; c_num += is_c; em_num += int(is_em); ac_num += is_ac
            syn_num += se; run_num += re; bleu_sum += b_score
            if is_c and not is_em and len(sdc_examples) < 10:
                sdc_examples.append({
                    "index": i,
                    "description": " ".join(test_data[i]["text"]),
                    "ground_truth": " ".join(gt_list[i]),
                    "predicted": preds[i],
                })
        return {
            "mode": mode,
            "programs_evaluated": p_num,
            "accuracy": c_num / p_num if p_num else 0.0,
            "exact_match_accuracy": em_num / p_num if p_num else 0.0,
            "50p_accuracy": ac_num / p_num if p_num else 0.0,
            "sdc": c_num - em_num,
            "almost_correct_only": ac_num - c_num,
            "syntax_error_freq": syn_num / t_num if t_num else 0.0,
            "runtime_exception_freq": run_num / t_num if t_num else 0.0,
            "bleu_reference": bleu_sum / p_num if p_num else 0.0,
            "sdc_examples": sdc_examples,
        }

    paper_m = _summarize(valid_idx, "paper_matched")
    strict_m = _summarize(list(range(len(test_data))), "strict_full")
    summary = {
        "timing": timing,
        "paper_matched": paper_m,
        "strict_full": strict_m,
        "qualitative": qualitative,
    }
    out_json = results_dir / f"metrics_scratch_{variant}_beam{beam_size}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Paper-Matched Results ===")
    print(json.dumps({k: v for k, v in paper_m.items() if k != "sdc_examples"}, indent=2))
    print("\n=== Qualitative & b<->d Swap ===")
    print(json.dumps(qualitative, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained from-scratch AutoCoder (VAC/GAC).")
    parser.add_argument("--ckpt", required=True, help="Path to best_vac.pt or best_gac.pt")
    parser.add_argument("--data-dir", required=True, help="Directory containing test.jsonl(.gz)")
    parser.add_argument("--orig-dir", required=True, help="Directory containing AlgoLisp evaluation/executor.py")
    parser.add_argument("--results-dir", required=True, help="Output directory for predictions, metrics & plots")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--swap-samples", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick smoke tests")
    args = parser.parse_args()

    evaluate_scratch(
        ckpt_path=args.ckpt,
        data_dir=args.data_dir,
        orig_dir=args.orig_dir,
        results_dir=args.results_dir,
        beam_size=args.beam_size,
        alpha=args.alpha,
        batch_size=args.batch_size,
        swap_samples=args.swap_samples,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
