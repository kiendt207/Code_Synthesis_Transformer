"""Dataset, vocabulary, dynamic padding collate_fn, and PyTorch Transformer masks for AlgoLisp."""

import argparse
import functools
import gzip
import json
import operator
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

# Reserved special tokens with fixed IDs across training and evaluation
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load AlgoLisp examples from a .jsonl or .jsonl.gz file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def flatten(tree: Any) -> list[str]:
    """Flatten a nested LISP syntax tree into a token sequence (O(N) via iadd)."""
    if not isinstance(tree, list):
        return [tree]
    return ["("] + functools.reduce(operator.iadd, (flatten(child) for child in tree), []) + [")"]


def find_split_file(data_dir: str | Path, split_name: str) -> Path:
    """Locate train/dev/test jsonl(.gz) file inside data_dir."""
    matches = sorted(Path(data_dir).glob(f"*{split_name}*.jsonl*"))
    if not matches:
        raise FileNotFoundError(f"Could not find '{split_name}' split in {data_dir}")
    for m in matches:
        if m.suffix == ".jsonl":
            return m
    return matches[0]


class Vocab:
    """Bidirectional token <-> ID mapping with JSON serialization."""

    def __init__(self, itos: list[str]) -> None:
        self.itos = list(itos)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, token_sequences: list[list[str]], min_freq: int = 1) -> "Vocab":
        """Build vocabulary from training token sequences sorted by frequency."""
        counts: Counter[str] = Counter(tok for seq in token_sequences for tok in seq)
        itos = list(SPECIAL_TOKENS)
        for tok, freq in counts.most_common():
            if freq >= min_freq and tok not in SPECIAL_TOKENS:
                itos.append(tok)
        return cls(itos)

    def encode(self, tokens: list[str], add_bos_eos: bool = False) -> list[int]:
        """Convert token list to integer IDs."""
        ids = [self.stoi.get(tok, UNK_ID) for tok in tokens]
        if add_bos_eos:
            return [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> list[str]:
        """Convert integer IDs back to tokens, skipping special tokens."""
        tokens: list[str] = []
        for idx in ids:
            if stop_at_eos and idx == EOS_ID:
                break
            if idx in (PAD_ID, BOS_ID, EOS_ID):
                continue
            tokens.append(self.itos[idx] if 0 <= idx < len(self.itos) else UNK_TOKEN)
        return tokens

    def __len__(self) -> int:
        return len(self.itos)


def save_vocabs(src_vocab: Vocab, tgt_vocab: Vocab, save_path: str | Path) -> None:
    """Save src and tgt vocabularies to a JSON file."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"src_itos": src_vocab.itos, "tgt_itos": tgt_vocab.itos}, indent=2),
        encoding="utf-8",
    )


def load_vocabs(vocab_path: str | Path) -> tuple[Vocab, Vocab]:
    """Load src and tgt vocabularies from a JSON file."""
    payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    return Vocab(payload["src_itos"]), Vocab(payload["tgt_itos"])


class AlgoLispDataset(Dataset[tuple[list[int], list[int]]]):
    """PyTorch Dataset storing pre-encoded (src_ids, tgt_ids) pairs in RAM."""

    def __init__(
        self,
        examples: list[dict[str, Any]],
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        max_src_len: int = 512,
        max_tgt_len: int = 512,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for ex in examples:
            src_ids = src_vocab.encode(ex["text"][:max_src_len], add_bos_eos=False)
            # Keep space for <bos> and <eos> around flattened LISP tokens
            tgt_tokens = flatten(ex["short_tree"])[: max_tgt_len - 2]
            tgt_ids = tgt_vocab.encode(tgt_tokens, add_bos_eos=True)
            self.samples.append((src_ids, tgt_ids))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def collate_algolisp_batch(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
    """Dynamically pad a batch and shift targets for teacher forcing."""
    bsz = len(batch)
    max_src = max(len(src) for src, _ in batch)
    max_tgt = max(len(tgt) for _, tgt in batch)

    src_tensor = torch.full((bsz, max_src), PAD_ID, dtype=torch.long)
    tgt_full = torch.full((bsz, max_tgt), PAD_ID, dtype=torch.long)

    for i, (src, tgt) in enumerate(batch):
        src_tensor[i, : len(src)] = torch.tensor(src, dtype=torch.long)
        tgt_full[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)

    # Teacher forcing shift: decoder consumes [<bos>, y_1..y_m], loss predicts [y_1..y_m, <eos>]
    tgt_in = tgt_full[:, :-1]
    tgt_out = tgt_full[:, 1:]

    return {
        "src_ids": src_tensor,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
    }


def create_transformer_masks(
    src_ids: torch.Tensor,
    tgt_in: torch.Tensor,
    pad_id: int = PAD_ID,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create boolean masks compatible with PyTorch 2.x nn.Transformer (True = masked out)."""
    tgt_len = tgt_in.size(1)
    # Upper-triangular causal mask prevents attending to future target tokens
    tgt_causal_mask = torch.triu(
        torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=tgt_in.device),
        diagonal=1,
    )
    src_key_padding_mask = src_ids.eq(pad_id)  # [B, T_src]
    tgt_key_padding_mask = tgt_in.eq(pad_id)   # [B, T_tgt]
    return tgt_causal_mask, src_key_padding_mask, tgt_key_padding_mask


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int = 100,
    num_workers: int = 2,
    vocab_path: str | Path | None = None,
) -> tuple[DataLoader[dict[str, torch.Tensor]], DataLoader[dict[str, torch.Tensor]], Vocab, Vocab]:
    """Load train/dev splits, build or load vocabularies, and return PyTorch DataLoaders."""
    train_raw = load_jsonl(find_split_file(data_dir, "train"))
    dev_raw = load_jsonl(find_split_file(data_dir, "dev"))

    if vocab_path is not None and Path(vocab_path).exists():
        src_vocab, tgt_vocab = load_vocabs(vocab_path)
    else:
        src_vocab = Vocab.build([ex["text"] for ex in train_raw], min_freq=1)
        tgt_vocab = Vocab.build([flatten(ex["short_tree"]) for ex in train_raw], min_freq=1)
        if vocab_path is not None:
            save_vocabs(src_vocab, tgt_vocab, vocab_path)

    train_ds = AlgoLispDataset(train_raw, src_vocab, tgt_vocab)
    dev_ds = AlgoLispDataset(dev_raw, src_vocab, tgt_vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_algolisp_batch,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_algolisp_batch,
    )
    return train_loader, dev_loader, src_vocab, tgt_vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity-check AlgoLisp Dataset and DataLoader.")
    parser.add_argument("--data-dir", required=True, help="Directory containing train/dev/test .jsonl(.gz)")
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    train_loader, dev_loader, src_vocab, tgt_vocab = build_dataloaders(args.data_dir, batch_size=args.batch_size)
    batch = next(iter(train_loader))
    tgt_mask, src_pad_mask, tgt_pad_mask = create_transformer_masks(batch["src_ids"], batch["tgt_in"])

    print(f"Src vocab size: {len(src_vocab)} | Tgt vocab size: {len(tgt_vocab)}")
    print(f"Train batches : {len(train_loader)} | Dev batches: {len(dev_loader)}")
    print(
        f"Batch shapes  : src_ids={tuple(batch['src_ids'].shape)}, "
        f"tgt_in={tuple(batch['tgt_in'].shape)}, tgt_out={tuple(batch['tgt_out'].shape)}"
    )
    print(
        f"Mask shapes   : tgt_causal={tuple(tgt_mask.shape)}, "
        f"src_pad={tuple(src_pad_mask.shape)}, tgt_pad={tuple(tgt_pad_mask.shape)}"
    )


if __name__ == "__main__":
    main()
