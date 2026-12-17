"""Hyperparameter configuration for AutoCoder From-Scratch (VAC & GAC) on AlgoLisp."""

from pathlib import Path
from typing import Any


def get_config(variant: str = "vac") -> dict[str, Any]:
    """Return AutoCoder training and model configuration matching Paper + inspected ckpt['opt']."""
    v = variant.lower()
    if v not in {"vac", "gac"}:
        raise ValueError(f"Unsupported variant '{variant}'. Expected 'vac' or 'gac'.")
    return {
        "variant": v,
        "use_aoa": v == "gac",
        "d_model": 512,
        "h": 8,
        "N": 6,
        "d_ff": 2048,
        "dropout": 0.1,
        "max_seq_len": 1024,
        "label_smoothing": 0.1,
        "lr_init": 2.0,
        "warmup_steps": 8000,
        "adam_beta1": 0.9,
        "adam_beta2": 0.998,
        "adam_eps": 1e-9,
        "grad_clip": 1.0,
        "batch_size": 100 if v == "vac" else 90,
        "accum_steps": 2,
        "num_epochs": 80,
        "bucket_mult": 20,
        "beam_size": 5,
        "length_penalty_alpha": 0.6,
        "seed": 3435,
    }


def get_weights_file_path(ckpt_dir: str | Path, variant: str, tag: str = "best") -> Path:
    """Build checkpoint path such as checkpoints/best_vac.pt or checkpoints/last_gac.pt."""
    return Path(ckpt_dir) / f"{tag}_{variant.lower()}.pt"
