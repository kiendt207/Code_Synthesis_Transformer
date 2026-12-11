import argparse
import functools
import gzip
import json
import operator
from collections import Counter
from pathlib import Path
from typing import Any


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def flatten(tree: Any) -> list[str]:
    """Flatten a nested LISP syntax tree into a token sequence (matches accuracy.py)."""
    if not isinstance(tree, list):
        return [tree]
    return ["("] + functools.reduce(operator.iadd, (flatten(child) for child in tree), []) + [")"]


def find_split_file(data_dir: Path, split_name: str) -> Path:
    """Locate train/dev/test jsonl(.gz) file inside data_dir."""
    matches = sorted(data_dir.glob(f"*{split_name}*.jsonl*"))
    if not matches:
        raise FileNotFoundError(f"Could not find '{split_name}' split in {data_dir}")
    # Prefer uncompressed .jsonl if both .jsonl and .jsonl.gz exist
    for m in matches:
        if m.suffix == ".jsonl":
            return m
    return matches[0]


def inspect_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Load train/dev/test splits and print dataset statistics."""
    data_dir = Path(data_dir)
    splits: dict[str, list[dict[str, Any]]] = {}

    # Load all three splits
    for name in ("train", "dev", "test"):
        file_path = find_split_file(data_dir, name)
        splits[name] = load_jsonl(file_path)
        print(f"{name:>5}: {len(splits[name]):,} examples ({file_path.name})")

    # Inspect the first test example
    sample = splits["test"][0]
    flat_code = flatten(sample["short_tree"])
    print("\n--- Sample Test Example (index 0) ---")
    print("keys      :", list(sample.keys()))
    print("text      :", " ".join(sample["text"]))
    print("short_tree:", sample["short_tree"])
    print("flattened :", " ".join(flat_code))
    print("args      :", sample["args"])
    print("num tests :", len(sample["tests"]), "| test[0]:", sample["tests"][0])

    # Compute vocabulary sizes and token lengths on the training split
    src_vocab = Counter(tok for ex in splits["train"] for tok in ex["text"])
    tgt_vocab = Counter(tok for ex in splits["train"] for tok in flatten(ex["short_tree"]))
    src_lens = [len(ex["text"]) for ex in splits["train"]]
    tgt_lens = [len(flatten(ex["short_tree"])) for ex in splits["train"]]

    summary = {
        "counts": {k: len(v) for k, v in splits.items()},
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "src_len_avg": sum(src_lens) / len(src_lens),
        "src_len_max": max(src_lens),
        "tgt_len_avg": sum(tgt_lens) / len(tgt_lens),
        "tgt_len_max": max(tgt_lens),
    }

    print(f"\nVocab size -> Input (text): {summary['src_vocab_size']} | Output (LISP): {summary['tgt_vocab_size']}")
    print(
        f"Seq length -> Input: avg={summary['src_len_avg']:.1f}, max={summary['src_len_max']} | "
        f"Output: avg={summary['tgt_len_avg']:.1f}, max={summary['tgt_len_max']}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect AlgoLisp dataset splits.")
    parser.add_argument("--data-dir", required=True, help="Directory containing train/dev/test .jsonl(.gz) files.")
    args = parser.parse_args()
    inspect_dataset(args.data_dir)


if __name__ == "__main__":
    main()
