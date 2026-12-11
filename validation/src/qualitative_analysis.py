"""Qualitative validation (Paper Sec 3.3 & Fig 2): Layer-4 attention heatmap and variable-swap robustness."""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from tqdm import tqdm

from evaluate_predictions import load_test_data
from run_inference import OpenNMTAutoCoder, greedy_decode_batch, load_autocoder_from_checkpoint


@torch.no_grad()
def decode_with_layer_attention(
    model: OpenNMTAutoCoder,
    tokens: list[str],
    src_itos: list[str],
    tgt_itos: list[str],
    device: torch.device,
    layer_idx: int = 3,
    max_len: int = 128,
) -> tuple[list[str], np.ndarray]:
    """Greedy-decode one sentence and return (output_tokens, avg_head_cross_attn [T_out, T_src])."""
    src_stoi = {t: i for i, t in enumerate(src_itos)}
    pad_idx = src_stoi["<blank>"]
    unk_idx = src_stoi["<unk>"]
    bos_idx = tgt_itos.index("<s>")
    eos_idx = tgt_itos.index("</s>")

    src_ids = torch.tensor([[src_stoi.get(t, unk_idx) for t in tokens]], dtype=torch.long, device=device)
    memory, src_pad_mask = model.encode(src_ids, pad_idx)
    caches = model.init_caches()

    next_tok = torch.tensor([[bos_idx]], dtype=torch.long, device=device)
    out_tokens: list[str] = []
    attn_rows: list[np.ndarray] = []

    for step in range(max_len):
        log_probs, layer_attns = model.decode_step(next_tok, step, memory, src_pad_mask, caches)
        pred_id = int(log_probs.argmax(dim=-1).item())
        if pred_id == eos_idx:
            break

        # layer_attns[layer_idx] has shape [1, num_heads, 1, T_src] -> average across all 8 heads
        avg_attn = layer_attns[layer_idx][0, :, 0, :].mean(dim=0).cpu().numpy()
        out_tokens.append(tgt_itos[pred_id])
        attn_rows.append(avg_attn)
        next_tok = torch.tensor([[pred_id]], dtype=torch.long, device=device)

    attn_matrix = np.stack(attn_rows, axis=0) if attn_rows else np.zeros((0, len(tokens)))
    return out_tokens, attn_matrix


def plot_figure2_heatmaps(
    input_tokens: list[str],
    vac_out: list[str],
    vac_attn: np.ndarray,
    gac_out: list[str],
    gac_attn: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot side-by-side Decoder Layer-4 cross-attention heatmaps (Paper Fig 2)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    panels = [
        ("VAC — Decoder Layer 4 Avg Cross-Attention", vac_out, vac_attn),
        ("GAC — Decoder Layer 4 Avg Cross-Attention", gac_out, gac_attn),
    ]

    for ax, (title, out_toks, mat) in zip(axes, panels):
        sns.heatmap(
            mat,
            ax=ax,
            cmap="YlGnBu",
            xticklabels=input_tokens,
            yticklabels=out_toks,
            annot=True,
            fmt=".2f",
            cbar=True,
            linewidths=0.4,
        )
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel("Input Tokens")
        ax.set_ylabel("Output Tokens")
        ax.tick_params(axis="x", rotation=40)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved Figure 2 heatmap to: {save_path}")


def run_single_sentence_probes(
    model: OpenNMTAutoCoder,
    label: str,
    src_itos: list[str],
    tgt_itos: list[str],
    device: torch.device,
) -> None:
    """Test Sec 3.3 variable-change and minimalistic description probes."""
    probes = [
        ("Original (var a)", "consider a number a , compute individual digits of a"),
        ("Swapped  (var b)", "consider a number b , compute individual digits of b"),
        ("Minimal  (var a)", "compute digits of a"),
        ("Minimal  (var b)", "compute digits of b"),
    ]
    print(f"\n--- {label}: Section 3.3 Single-Sentence Probes ---")
    for name, sent in probes:
        out_toks, _ = decode_with_layer_attention(model, sent.split(), src_itos, tgt_itos, device)
        print(f"  {name:<18} | IN : {sent}")
        print(f"  {'':<18} | OUT: {' '.join(out_toks)}")


def swap_bd_example(ex: dict[str, Any]) -> dict[str, Any]:
    """Interchange variable names 'b' and 'd' consistently in text, args, tests, and short_tree."""
    swap = {"b": "d", "d": "b"}

    def _swap_tree(node: Any) -> Any:
        if isinstance(node, list):
            return [_swap_tree(c) for c in node]
        return swap.get(node, node)

    swapped_tests = []
    for t in ex["tests"]:
        new_in = {swap.get(k, k): v for k, v in t["input"].items()}
        swapped_tests.append({"input": new_in, "output": t["output"]})

    return {
        "text": [swap.get(tok, tok) for tok in ex["text"]],
        "args": {swap.get(k, k): v for k, v in ex["args"].items()},
        "tests": swapped_tests,
        "short_tree": _swap_tree(ex["short_tree"]),
    }


def evaluate_variable_swap_bd(
    model: OpenNMTAutoCoder,
    label: str,
    src_itos: list[str],
    tgt_itos: list[str],
    bd_examples: list[dict[str, Any]],
    orig_dir: str | Path,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Measure accuracy drop and unchanged-output rate when swapping variables b <-> d."""
    orig_path = str(Path(orig_dir).resolve())
    if orig_path not in sys.path:
        sys.path.insert(0, orig_path)
    from evaluation import executor  # type: ignore[import-not-found]

    src_stoi = {t: i for i, t in enumerate(src_itos)}
    unk_idx, pad_idx = src_stoi["<unk>"], src_stoi["<blank>"]
    bos_idx, eos_idx = tgt_itos.index("<s>"), tgt_itos.index("</s>")

    swapped_examples = [swap_bd_example(ex) for ex in bd_examples]

    def _decode_list(examples: list[dict[str, Any]]) -> list[list[str]]:
        encoded = [[src_stoi.get(t, unk_idx) for t in ex["text"]] for ex in examples]
        outs: list[list[str]] = []
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            max_len = max(len(s) for s in batch)
            src_t = torch.full((len(batch), max_len), pad_idx, dtype=torch.long, device=device)
            for i, seq in enumerate(batch):
                src_t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            pred_ids = greedy_decode_batch(model, src_t, pad_idx, bos_idx, eos_idx, max_len=512)
            outs.extend([[tgt_itos[idx] for idx in seq] for seq in pred_ids])
        return outs

    orig_preds = _decode_list(bd_examples)
    swap_preds = _decode_list(swapped_examples)

    orig_correct = 0
    swap_correct = 0
    unchanged_on_orig_correct = 0
    failure_samples: list[dict[str, str]] = []

    for i in tqdm(range(len(bd_examples)), desc=f"{label} b<->d swap eval"):
        ex_o, ex_s = bd_examples[i], swapped_examples[i]
        stat_o = executor.evaluate_code(
            orig_preds[i] + [")"] * 10, list(ex_o["args"].items()), ex_o["tests"], executor.get_executor()
        )
        stat_s = executor.evaluate_code(
            swap_preds[i] + [")"] * 10, list(ex_s["args"].items()), ex_s["tests"], executor.get_executor()
        )

        ok_o = int(stat_o["tests-executed"] > 0 and stat_o["tests-executed"] == stat_o["tests-passed"])
        ok_s = int(stat_s["tests-executed"] > 0 and stat_s["tests-executed"] == stat_s["tests-passed"])
        orig_correct += ok_o
        swap_correct += ok_s

        if ok_o:
            is_unchanged = orig_preds[i] == swap_preds[i]
            unchanged_on_orig_correct += int(is_unchanged)
            if not ok_s and len(failure_samples) < 3:
                failure_samples.append(
                    {
                        "orig_text": " ".join(ex_o["text"]),
                        "swap_text": " ".join(ex_s["text"]),
                        "orig_pred": " ".join(orig_preds[i]),
                        "swap_pred": " ".join(swap_preds[i]),
                        "unchanged": str(is_unchanged),
                    }
                )
        if (i + 1) % 100 == 0:
            gc.collect()

    n = len(bd_examples)
    orig_acc = orig_correct / n if n else 0.0
    swap_acc = swap_correct / n if n else 0.0
    unchanged_rate = unchanged_on_orig_correct / orig_correct if orig_correct else 0.0

    return {
        "variant": label,
        "num_examples": n,
        "orig_acc": orig_acc,
        "swap_acc": swap_acc,
        "acc_drop": orig_acc - swap_acc,
        "unchanged_output_rate": unchanged_rate,
        "failure_samples": failure_samples,
    }


def run_qualitative_validation(
    vac_ckpt: str | Path,
    gac_ckpt: str | Path,
    test_jsonl: str | Path,
    orig_dir: str | Path,
    results_dir: str | Path,
    max_swap_examples: int = 300,
) -> dict[str, Any]:
    """Run both Figure 2 attention visualization and b<->d adversarial variable-swap evaluation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    test_data = load_test_data(test_jsonl)
    bd_examples = [
        ex for ex in test_data
        if ("b" in ex["args"] and "d" in ex["args"] and "b" in ex["text"] and "d" in ex["text"])
    ][:max_swap_examples]
    print(f"Selected {len(bd_examples)} test examples containing both variables 'b' and 'd'.")

    fig2_tokens = ["consider", "a", "number", "a", ",", "compute", "individual", "digits", "of", "a"]

    # 1) Evaluate VAC
    vac_model, src_itos, tgt_itos = load_autocoder_from_checkpoint(vac_ckpt, device)
    vac_out, vac_attn = decode_with_layer_attention(vac_model, fig2_tokens, src_itos, tgt_itos, device, layer_idx=3)
    run_single_sentence_probes(vac_model, "VAC", src_itos, tgt_itos, device)
    vac_swap = evaluate_variable_swap_bd(vac_model, "VAC", src_itos, tgt_itos, bd_examples, orig_dir, device)
    del vac_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2) Evaluate GAC
    gac_model, src_itos, tgt_itos = load_autocoder_from_checkpoint(gac_ckpt, device)
    gac_out, gac_attn = decode_with_layer_attention(gac_model, fig2_tokens, src_itos, tgt_itos, device, layer_idx=3)
    run_single_sentence_probes(gac_model, "GAC", src_itos, tgt_itos, device)
    gac_swap = evaluate_variable_swap_bd(gac_model, "GAC", src_itos, tgt_itos, bd_examples, orig_dir, device)
    del gac_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3) Plot Figure 2 side-by-side heatmaps
    plot_figure2_heatmaps(
        fig2_tokens, vac_out, vac_attn, gac_out, gac_attn, save_path=results_dir / "fig2_attention_layer4.png"
    )

    # 4) Print b <-> d adversarial robustness summary table
    print("\n================ ADVERSARIAL VARIABLE-SWAP (b <-> d) SUMMARY ================")
    header = f"{'Metric':<34} | {'VAC':>12} | {'GAC':>12}"
    print(header)
    print("-" * len(header))
    print(f"{'Examples tested (has b & d)':<34} | {vac_swap['num_examples']:>12} | {gac_swap['num_examples']:>12}")
    print(f"{'Original Accuracy (10/10)':<34} | {vac_swap['orig_acc']:>12.4f} | {gac_swap['orig_acc']:>12.4f}")
    print(f"{'Swapped b<->d Accuracy (10/10)':<34} | {vac_swap['swap_acc']:>12.4f} | {gac_swap['swap_acc']:>12.4f}")
    print(f"{'Accuracy Drop (Orig - Swap)':<34} | {vac_swap['acc_drop']:>12.4f} | {gac_swap['acc_drop']:>12.4f}")
    print(
        f"{'Unchanged Output Rate (memorized)':<34} | {vac_swap['unchanged_output_rate']:>12.4f} | "
        f"{gac_swap['unchanged_output_rate']:>12.4f}"
    )

    print("\n--- Sample b<->d Swap Failure Cases (VAC) ---")
    for ex in vac_swap["failure_samples"]:
        print(f"\n  ORIG IN  : {ex['orig_text'][:120]}")
        print(f"  ORIG PRED: {ex['orig_pred'][:120]}")
        print(f"  SWAP PRED: {ex['swap_pred'][:120]}  (unchanged={ex['unchanged']})")

    summary = {"vac_swap": vac_swap, "gac_swap": gac_swap, "fig2_vac_out": vac_out, "fig2_gac_out": gac_out}
    out_json = results_dir / "qualitative_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved qualitative summary to: {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sec 3.3 qualitative validation (Fig 2 + b<->d swap).")
    parser.add_argument("--vac-ckpt", required=True)
    parser.add_argument("--gac-ckpt", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--orig-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--max-swap-examples", type=int, default=300)
    args = parser.parse_args()
    run_qualitative_validation(
        args.vac_ckpt, args.gac_ckpt, args.test_jsonl, args.orig_dir, args.results_dir, args.max_swap_examples
    )


if __name__ == "__main__":
    main()
