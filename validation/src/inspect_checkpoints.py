"""Safely inspect OpenNMT-py 1.1.1 checkpoints (VAC & GAC) on PyTorch 2.x."""

import argparse
import pickle
import types
from pathlib import Path
from typing import Any

import torch


class _StubObject:
    """Placeholder for legacy torchtext/onmt objects during unpickling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _default_unk_index() -> int:
    """Fallback factory for legacy torchtext.vocab._default_unk_index."""
    return 0


class _LegacyOpenNMTUnpickler(pickle.Unpickler):
    """Custom unpickler that stubs missing torchtext/onmt classes."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torchtext.vocab" and name == "_default_unk_index":
            return _default_unk_index
        if module.startswith(("torchtext", "onmt")):
            return _StubObject
        return super().find_class(module, name)


def _build_legacy_pickle_module() -> types.ModuleType:
    """Create a pickle-compatible module using _LegacyOpenNMTUnpickler."""
    mod = types.ModuleType("legacy_onmt_pickle")
    for attr in dir(pickle):
        setattr(mod, attr, getattr(pickle, attr))
    mod.Unpickler = _LegacyOpenNMTUnpickler  # type: ignore[attr-defined]
    mod.load = lambda f, **kw: _LegacyOpenNMTUnpickler(f, **kw).load()  # type: ignore[attr-defined]
    return mod


def load_opennmt_checkpoint(ckpt_path: str | Path) -> dict[str, Any]:
    """Load an OpenNMT-py 1.1.1 .pt checkpoint on modern PyTorch without torchtext."""
    legacy_pickle = _build_legacy_pickle_module()
    return torch.load(
        Path(ckpt_path),
        map_location="cpu",
        pickle_module=legacy_pickle,
        weights_only=False,
    )


def _extract_itos(obj: Any) -> list[str] | None:
    """Recursively locate the token list (itos) inside a stubbed Field/Vocab object."""
    if obj is None:
        return None
    if hasattr(obj, "itos") and isinstance(obj.itos, list):
        return obj.itos
    for attr in ("vocab", "base_field"):
        if hasattr(obj, attr):
            res = _extract_itos(getattr(obj, attr))
            if res is not None:
                return res
    if hasattr(obj, "fields") and isinstance(obj.fields, (list, tuple)):
        for item in obj.fields:
            candidate = item[1] if isinstance(item, tuple) and len(item) == 2 else item
            res = _extract_itos(candidate)
            if res is not None:
                return res
    return None


def extract_vocabs(ckpt: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract (src_itos, tgt_itos) token lists from an OpenNMT checkpoint."""
    raw_vocab = ckpt["vocab"]
    vocab_map = dict(raw_vocab) if isinstance(raw_vocab, list) else raw_vocab
    src_itos = _extract_itos(vocab_map.get("src"))
    tgt_itos = _extract_itos(vocab_map.get("tgt"))
    if src_itos is None or tgt_itos is None:
        raise ValueError(f"Could not extract src/tgt itos from vocab keys: {list(vocab_map.keys())}")
    return src_itos, tgt_itos


def inspect_checkpoint(ckpt_path: str | Path, label: str) -> dict[str, Any]:
    """Print hyperparameters, vocab summary, and tensor shapes of a checkpoint."""
    ckpt = load_opennmt_checkpoint(ckpt_path)
    opt = vars(ckpt["opt"]) if hasattr(ckpt["opt"], "__dict__") else dict(ckpt["opt"])
    model_sd: dict[str, torch.Tensor] = ckpt["model"]
    gen_sd: dict[str, torch.Tensor] = ckpt.get("generator", {})
    src_itos, tgt_itos = extract_vocabs(ckpt)

    opt_keys = [
        "encoder_type", "decoder_type", "layers", "enc_layers", "dec_layers",
        "heads", "word_vec_size", "src_word_vec_size", "tgt_word_vec_size",
        "rnn_size", "enc_rnn_size", "dec_rnn_size", "transformer_ff",
        "position_encoding", "share_embeddings", "share_decoder_embeddings",
        "dropout", "attention_dropout", "label_smoothing",
        "optim", "learning_rate", "decay_method", "warmup_steps",
        "adam_beta1", "adam_beta2", "batch_size", "batch_type",
        "accum_count", "train_steps", "self_attn_type",
    ]

    model_params = sum(t.numel() for t in model_sd.values())
    gen_params = sum(t.numel() for t in gen_sd.values())

    print(f"\n================ {label} ({Path(ckpt_path).name}) ================")
    print("Top-level keys:", list(ckpt.keys()))
    print(f"Parameters    : model={model_params:,} | generator={gen_params:,} | total={model_params + gen_params:,}")
    print(f"Src vocab ({len(src_itos)}): first 10 -> {src_itos[:10]}")
    print(f"Tgt vocab ({len(tgt_itos)}): first 10 -> {tgt_itos[:10]}")

    print("\n--- Selected Training Options (ckpt['opt']) ---")
    for k in opt_keys:
        if k in opt:
            print(f"  {k:<26}: {opt[k]}")

    print("\n--- Key Tensor Shapes (Embeddings, Layer 0, Generator) ---")
    for k, v in model_sd.items():
        if any(p in k for p in ("embeddings", "transformer.0.", "transformer_layers.0.", "layer_norm")):
            print(f"  {k:<62}: {tuple(v.shape)}")
    for k, v in gen_sd.items():
        print(f"  generator.{k:<52}: {tuple(v.shape)}")

    return {
        "opt": opt,
        "src_itos": src_itos,
        "tgt_itos": tgt_itos,
        "model_keys": set(model_sd.keys()),
    }


def compare_vac_and_gac(vac_path: str | Path, gac_path: str | Path) -> None:
    """Inspect both checkpoints and print the exact parameter-key difference."""
    vac_info = inspect_checkpoint(vac_path, "VAC")
    gac_info = inspect_checkpoint(gac_path, "GAC")

    only_vac = sorted(vac_info["model_keys"] - gac_info["model_keys"])
    only_gac = sorted(gac_info["model_keys"] - vac_info["model_keys"])

    print("\n================ STRUCTURAL DIFF: VAC vs GAC ================")
    print(f"Keys ONLY in VAC ({len(only_vac)}):")
    for k in only_vac:
        print("  -", k)
    print(f"Keys ONLY in GAC ({len(only_gac)}):")
    for k in only_gac:
        print("  +", k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect OpenNMT VAC and GAC checkpoints.")
    parser.add_argument("--vac", required=True, help="Path to vac_algolisp.pt")
    parser.add_argument("--gac", required=True, help="Path to gac_algolisp.pt")
    args = parser.parse_args()
    compare_vac_and_gac(args.vac, args.gac)


if __name__ == "__main__":
    main()
