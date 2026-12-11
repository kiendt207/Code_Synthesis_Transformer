"""Fast, memory-safe AlgoLisp evaluator comparing VAC & GAC predictions with Paper Table 1 & Sec 3.3."""

import argparse
import functools
import gc
import gzip
import json
import operator
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm


def flatten(tree: Any) -> list[str]:
    """Flatten a nested LISP syntax tree into a token sequence."""
    if not isinstance(tree, list):
        return [tree]
    return ["("] + functools.reduce(operator.iadd, (flatten(child) for child in tree), []) + [")"]


def load_test_data(test_jsonl: str | Path) -> list[dict[str, Any]]:
    """Read AlgoLisp test.jsonl(.gz) examples."""
    path = Path(test_jsonl)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _import_algolisp_eval(orig_dir: str | Path) -> tuple[Any, Any]:
    """Import author's original AlgoLisp bleu and executor modules."""
    orig_path = str(Path(orig_dir).resolve())
    if orig_path not in sys.path:
        sys.path.insert(0, orig_path)
    from evaluation import bleu, executor  # type: ignore[import-not-found]

    return bleu, executor


def compute_gt_stats_once(
    data: list[dict[str, Any]],
    ground_truth: list[list[str]],
    schemas: list[list[tuple[str, str]]],
    executor_mod: Any,
) -> list[tuple[int, int, int, int]]:
    """Execute ground-truth programs once and cache compact (executed, passed, syntax_err, runtime_err) tuples."""
    gt_stats: list[tuple[int, int, int, int]] = []
    for i in tqdm(range(len(data)), desc="Checking ground-truth (once)"):
        exec_inst = executor_mod.get_executor()
        s = executor_mod.evaluate_code(ground_truth[i] + [")"] * 10, schemas[i], data[i]["tests"], exec_inst)
        gt_stats.append((s["tests-executed"], s["tests-passed"], s["syntax-error"], s["runtime-exception"]))
        if (i + 1) % 500 == 0:
            gc.collect()
    gc.collect()
    return gt_stats


def evaluate_predictions_fast(
    pred_txt: str | Path,
    data: list[dict[str, Any]],
    ground_truth: list[list[str]],
    schemas: list[list[tuple[str, str]]],
    gt_stats_cache: list[tuple[int, int, int, int]],
    orig_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate predictions in a single pass, reusing cached GT execution for exact matches."""
    bleu, executor = _import_algolisp_eval(orig_dir)

    with open(pred_txt, "r", encoding="utf-8") as f:
        preds = [line.strip().split() for line in f]

    n = min(len(data), len(preds))

    def _new_bucket(mode: str) -> dict[str, Any]:
        return {
            "mode": mode,
            "programs_num": 0,
            "tests_num": 0,
            "correct_num": 0,
            "exact_match_num": 0,
            "almost_correct_num": 0,
            "syntax_err_num": 0,
            "runtime_err_num": 0,
            "bleu_sum": 0.0,
            "sdc_sqr_num": 0,
            "sdc_examples": [],
        }

    def _update(
        bucket: dict[str, Any],
        idx: int,
        pred_toks: list[str],
        stat_tuple: tuple[int, int, int, int],
    ) -> None:
        t_exec, t_pass, syn_err, run_err = stat_tuple
        is_exact = pred_toks == ground_truth[idx]
        is_correct = int(t_exec > 0 and t_exec == t_pass)
        is_almost = int(is_correct != 0 or (t_exec > 1 and (t_pass / t_exec) >= 0.5))

        try:
            b_score = float(bleu.compute_bleu([ground_truth[idx]], [pred_toks]).item())
        except ZeroDivisionError:
            b_score = 0.0

        bucket["programs_num"] += 1
        bucket["tests_num"] += t_exec
        bucket["correct_num"] += is_correct
        bucket["exact_match_num"] += int(is_exact)
        bucket["almost_correct_num"] += is_almost
        bucket["syntax_err_num"] += syn_err
        bucket["runtime_err_num"] += run_err
        bucket["bleu_sum"] += b_score

        if is_correct and not is_exact:
            # Track SDCs caused by dataset notation difference: (sqr x) vs (* x x)
            if ("sqr" in pred_toks) and ("sqr" not in ground_truth[idx]):
                bucket["sdc_sqr_num"] += 1
            elif len(bucket["sdc_examples"]) < 10:
                bucket["sdc_examples"].append(
                    {
                        "index": idx,
                        "description": " ".join(data[idx]["text"]),
                        "ground_truth": " ".join(ground_truth[idx]),
                        "predicted": " ".join(pred_toks),
                    }
                )

    def _finalize(b: dict[str, Any]) -> dict[str, Any]:
        p = b["programs_num"]
        t = b["tests_num"]
        sdc = b["correct_num"] - b["exact_match_num"]
        return {
            "mode": b["mode"],
            "programs_evaluated": p,
            "tests_executed": t,
            "accuracy": b["correct_num"] / p if p else 0.0,
            "exact_match_accuracy": b["exact_match_num"] / p if p else 0.0,
            "50p_accuracy": b["almost_correct_num"] / p if p else 0.0,
            "correct_program_num": b["correct_num"],
            "exact_code_match_num": b["exact_match_num"],
            "sdc": sdc,
            "sdc_sqr_related": b["sdc_sqr_num"],
            "sdc_non_sqr": sdc - b["sdc_sqr_num"],
            "almost_correct_num": b["almost_correct_num"],
            "almost_correct_minus_exact": b["almost_correct_num"] - b["exact_match_num"],
            "almost_correct_only": b["almost_correct_num"] - b["correct_num"],
            "syntax_error_freq": b["syntax_err_num"] / t if t else 0.0,
            "runtime_exception_freq": b["runtime_err_num"] / t if t else 0.0,
            "bleu_reference": b["bleu_sum"] / p if p else 0.0,
            "sdc_examples": b["sdc_examples"],
        }

    paper_bucket = _new_bucket("paper_matched")
    strict_bucket = _new_bucket("strict_full")
    executed_non_exact = 0

    for i in tqdm(range(n), desc=f"Evaluating {Path(pred_txt).name}"):
        gt_stat = gt_stats_cache[i]
        gt_valid = gt_stat[0] > 0 and gt_stat[0] == gt_stat[1]

        # Reuse cached GT execution whenever prediction is an exact token match
        if preds[i] == ground_truth[i]:
            raw_stat = gt_stat
        else:
            exec_inst = executor.get_executor()
            s = executor.evaluate_code(preds[i] + [")"] * 10, schemas[i], data[i]["tests"], exec_inst)
            raw_stat = (s["tests-executed"], s["tests-passed"], s["syntax-error"], s["runtime-exception"])
            executed_non_exact += 1
            if executed_non_exact % 250 == 0:
                gc.collect()

        # Strict mode evaluates raw model predictions on all test examples
        _update(strict_bucket, i, preds[i], raw_stat)

        # Paper-matched mode filters to valid ground-truth examples and applies cf_229 rule
        if gt_valid:
            use_cf229_override = (
                bool(data[i].get("nodes"))
                and data[i]["nodes"][0] == "cf_229_abbreviation"
                and any(len(tok.split()) > 1 for tok in ground_truth[i])
            )
            if use_cf229_override:
                _update(paper_bucket, i, ground_truth[i], gt_stat)
            else:
                _update(paper_bucket, i, preds[i], raw_stat)

    gc.collect()
    print(f"  -> {Path(pred_txt).name}: ran executor on {executed_non_exact} non-exact examples (reused GT for {n - executed_non_exact})")
    return _finalize(paper_bucket), _finalize(strict_bucket)


def print_comparison_table(
    vac_metrics: dict[str, Any],
    gac_metrics: dict[str, Any],
    vac_timing: dict[str, Any] | None = None,
    gac_timing: dict[str, Any] | None = None,
) -> None:
    """Print side-by-side comparison of Paper numbers vs Validated checkpoints."""
    print(f"\n================ VALIDATION SUMMARY ({vac_metrics['mode']}) ================")
    header = f"{'Metric':<34} | {'Paper VAC':>10} | {'Val VAC':>10} | {'Paper GAC':>10} | {'Val GAC':>10}"
    print(header)
    print("-" * len(header))
    print(
        f"{'Programs evaluated (N)':<34} | {'-':>10} | {vac_metrics['programs_evaluated']:>10} | "
        f"{'-':>10} | {gac_metrics['programs_evaluated']:>10}"
    )
    print(
        f"{'Execution Accuracy (10/10)':<34} | {'0.968':>10} | {vac_metrics['accuracy']:>10.4f} | "
        f"{'0.963':>10} | {gac_metrics['accuracy']:>10.4f}"
    )
    print(
        f"{'Exact Match Accuracy':<34} | {'-':>10} | {vac_metrics['exact_match_accuracy']:>10.4f} | "
        f"{'-':>10} | {gac_metrics['exact_match_accuracy']:>10.4f}"
    )
    print(
        f"{'SDC (Correct - Exact Match)':<34} | {'52':>10} | {vac_metrics['sdc']:>10} | "
        f"{'69':>10} | {gac_metrics['sdc']:>10}"
    )
    print(
        f"{'SDC (excluding sqr-only diffs)':<34} | {'52':>10} | {vac_metrics['sdc_non_sqr']:>10} | "
        f"{'69':>10} | {gac_metrics['sdc_non_sqr']:>10}"
    )
    print(
        f"{'Almost Correct - Exact Match':<34} | {'58':>10} | {vac_metrics['almost_correct_minus_exact']:>10} | "
        f"{'70':>10} | {gac_metrics['almost_correct_minus_exact']:>10}"
    )
    print(
        f"{'50p Accuracy (>=50% tests)':<34} | {'-':>10} | {vac_metrics['50p_accuracy']:>10.4f} | "
        f"{'-':>10} | {gac_metrics['50p_accuracy']:>10.4f}"
    )
    print(
        f"{'Syntax Error Freq':<34} | {'~0.0':>10} | {vac_metrics['syntax_error_freq']:>10.5f} | "
        f"{'~0.0':>10} | {gac_metrics['syntax_error_freq']:>10.5f}"
    )
    print(
        f"{'Runtime Exception Freq':<34} | {'~0.0':>10} | {vac_metrics['runtime_exception_freq']:>10.5f} | "
        f"{'~0.0':>10} | {gac_metrics['runtime_exception_freq']:>10.5f}"
    )
    if vac_timing and gac_timing:
        print(
            f"{'Inference Time total (sec)':<34} | {'-':>10} | {vac_timing['total_time_sec']:>10.2f} | "
            f"{'-':>10} | {gac_timing['total_time_sec']:>10.2f}"
        )
        print(
            f"{'Inference Time (ms / example)':<34} | {'-':>10} | {vac_timing['ms_per_example']:>10.2f} | "
            f"{'-':>10} | {gac_timing['ms_per_example']:>10.2f}"
        )
    print(
        f"{'(Ref) BLEU score':<34} | {'-':>10} | {vac_metrics['bleu_reference']:>10.4f} | "
        f"{'-':>10} | {gac_metrics['bleu_reference']:>10.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast single-pass evaluation of VAC and GAC predictions.")
    parser.add_argument("--vac-pred", required=True, help="Path to VAC predicted .txt")
    parser.add_argument("--gac-pred", required=True, help="Path to GAC predicted .txt")
    parser.add_argument("--test-jsonl", required=True, help="Path to test.jsonl(.gz)")
    parser.add_argument("--orig-dir", required=True, help="Path to author's Drive folder containing evaluation/")
    parser.add_argument("--limit", type=int, default=None, help="Optional subset limit")
    args = parser.parse_args()

    _, executor = _import_algolisp_eval(args.orig_dir)
    data = load_test_data(args.test_jsonl)
    if args.limit is not None:
        data = data[: args.limit]

    ground_truth = [flatten(ex["short_tree"]) for ex in data]
    schemas = [list(ex["args"].items()) for ex in data]
    gt_stats_cache = compute_gt_stats_once(data, ground_truth, schemas, executor)

    vac_paper, vac_strict = evaluate_predictions_fast(
        args.vac_pred, data, ground_truth, schemas, gt_stats_cache, args.orig_dir
    )
    gac_paper, gac_strict = evaluate_predictions_fast(
        args.gac_pred, data, ground_truth, schemas, gt_stats_cache, args.orig_dir
    )
    print_comparison_table(vac_paper, gac_paper)
    print_comparison_table(vac_strict, gac_strict)


if __name__ == "__main__":
    main()
