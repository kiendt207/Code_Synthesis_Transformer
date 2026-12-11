"""Baseline Seq2Tree (Bi-LSTM Encoder + Parent-Feeding Tree Decoder with Luong Attention) for AlgoLisp."""

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataset import PAD_ID, UNK_ID, Vocab, find_split_file, flatten, load_jsonl

# Tree-decoder special tokens with fixed IDs
TREE_PAD_ID = 0
TREE_UNK_ID = 1
TREE_BOS_ID = 2
TREE_NT_ID = 3   # Non-terminal placeholder: opens a nested child subtree
TREE_END_ID = 4  # End-of-children marker for the current parent node
TREE_SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<nt>", "</nt>"]


def extract_tree_leaves(tree: Any) -> list[str]:
    """Collect all leaf tokens from a nested short_tree (no parentheses needed)."""
    if not isinstance(tree, list):
        return [str(tree)]
    leaves: list[str] = []
    for child in tree:
        leaves.extend(extract_tree_leaves(child))
    return leaves


class TreeVocab:
    """Vocabulary for Seq2Tree decoder leaf tokens plus structural tokens (<nt>, </nt>)."""

    def __init__(self, itos: list[str]) -> None:
        self.itos = list(itos)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    @classmethod
    def build(cls, trees: list[Any]) -> "TreeVocab":
        counts: Counter[str] = Counter(tok for t in trees for tok in extract_tree_leaves(t))
        itos = list(TREE_SPECIAL_TOKENS)
        for tok, _ in counts.most_common():
            if tok not in TREE_SPECIAL_TOKENS:
                itos.append(tok)
        return cls(itos)

    def __len__(self) -> int:
        return len(self.itos)


def tree_to_bfs_steps(tree: Any, tree_vocab: TreeVocab) -> tuple[list[int], list[int], list[int], list[int]]:
    """Convert nested short_tree into BFS decoding steps (in_toks, tgt_toks, parent_idxs, prev_idxs).

    Step 0 is reserved for the root encoder state (h_enc, c_enc).
    Decoding steps are indexed 1..T, guaranteeing 0 <= parent_idx, prev_idx < step.
    """
    root = tree if isinstance(tree, list) else [tree]
    queue: deque[tuple[list[Any], int]] = deque([(root, 0)])

    in_toks: list[int] = []
    tgt_toks: list[int] = []
    parent_idxs: list[int] = []
    prev_idxs: list[int] = []
    cur_step = 0

    while queue:
        children, p_idx = queue.popleft()
        prev_tok = TREE_BOS_ID
        prev_step = p_idx

        for child in children:
            cur_step += 1
            in_toks.append(prev_tok)
            parent_idxs.append(p_idx)
            prev_idxs.append(prev_step)

            if isinstance(child, list):
                tgt_toks.append(TREE_NT_ID)
                queue.append((child, cur_step))
                prev_tok = TREE_NT_ID
            else:
                tok_id = tree_vocab.stoi.get(str(child), TREE_UNK_ID)
                tgt_toks.append(tok_id)
                prev_tok = tok_id
            prev_step = cur_step

        # Terminate current parent's child list with </nt>
        cur_step += 1
        in_toks.append(prev_tok)
        tgt_toks.append(TREE_END_ID)
        parent_idxs.append(p_idx)
        prev_idxs.append(prev_step)

    return in_toks, tgt_toks, parent_idxs, prev_idxs


class AlgoLispTreeDataset(Dataset[tuple[list[int], list[int], list[int], list[int], list[int]]]):
    """Dataset storing pre-encoded source tokens and BFS tree decoding transitions."""

    def __init__(
        self,
        examples: list[dict[str, Any]],
        src_vocab: Vocab,
        tree_vocab: TreeVocab,
        max_src_len: int = 512,
        max_tree_steps: int = 400,
    ) -> None:
        self.samples: list[tuple[list[int], list[int], list[int], list[int], list[int]]] = []
        for ex in examples:
            src_ids = src_vocab.encode(ex["text"][:max_src_len], add_bos_eos=False)
            in_t, tgt_t, p_idx, prev_idx = tree_to_bfs_steps(ex["short_tree"], tree_vocab)
            if len(tgt_t) <= max_tree_steps:
                self.samples.append((src_ids, in_t, tgt_t, p_idx, prev_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
        return self.samples[idx]


def collate_tree_batch(
    batch: list[tuple[list[int], list[int], list[int], list[int], list[int]]]
) -> dict[str, torch.Tensor]:
    """Dynamically pad source sequences and BFS tree steps for parallel GPU batching."""
    bsz = len(batch)
    max_src = max(len(x[0]) for x in batch)
    max_steps = max(len(x[1]) for x in batch)

    src_ids = torch.full((bsz, max_src), PAD_ID, dtype=torch.long)
    src_lens = torch.zeros(bsz, dtype=torch.long)
    in_toks = torch.full((bsz, max_steps), TREE_PAD_ID, dtype=torch.long)
    tgt_toks = torch.full((bsz, max_steps), TREE_PAD_ID, dtype=torch.long)
    parent_idxs = torch.zeros((bsz, max_steps), dtype=torch.long)
    prev_idxs = torch.zeros((bsz, max_steps), dtype=torch.long)

    for i, (s, it, tt, pi, pri) in enumerate(batch):
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src_lens[i] = len(s)
        t_len = len(it)
        in_toks[i, :t_len] = torch.tensor(it, dtype=torch.long)
        tgt_toks[i, :t_len] = torch.tensor(tt, dtype=torch.long)
        parent_idxs[i, :t_len] = torch.tensor(pi, dtype=torch.long)
        prev_idxs[i, :t_len] = torch.tensor(pri, dtype=torch.long)

    return {
        "src_ids": src_ids,
        "src_lens": src_lens,
        "in_toks": in_toks,
        "tgt_toks": tgt_toks,
        "parent_idxs": parent_idxs,
        "prev_idxs": prev_idxs,
    }


class Seq2TreeModel(nn.Module):
    """Seq2Tree: Bidirectional LSTM Encoder + Parent-Feeding Tree LSTMCell Decoder with Luong Attention."""

    def __init__(
        self,
        src_vocab_size: int,
        tree_vocab_size: int,
        emb_dim: int = 256,
        hidden_size: int = 256,
        enc_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        assert hidden_size % 2 == 0, "hidden_size must be even for bidirectional encoder"
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.tree_vocab_size = tree_vocab_size

        self.src_emb = nn.Embedding(src_vocab_size, emb_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tree_vocab_size, emb_dim, padding_idx=TREE_PAD_ID)
        self.dropout = nn.Dropout(dropout)

        # Bidirectional LSTM encoder -> hidden_size // 2 per direction -> total hidden_size
        self.encoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size // 2,
            num_layers=enc_layers,
            bidirectional=True,
            dropout=dropout if enc_layers > 1 else 0.0,
            batch_first=True,
        )

        # Parent-feeding LSTMCell: input = concat([prev_sibling_emb, parent_hidden])
        self.dec_cell = nn.LSTMCell(input_size=emb_dim + hidden_size, hidden_size=hidden_size)

        # Luong general attention and output readout layers
        self.attn_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.concat_proj = nn.Linear(2 * hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, tree_vocab_size)

    def encode(
        self, src_ids: torch.Tensor, src_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode source descriptions and return (enc_out, enc_keys, src_pad_mask, h_root, c_root)."""
        emb = self.dropout(self.src_emb(src_ids))
        packed = nn.utils.rnn.pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h_n, c_n) = self.encoder(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=src_ids.size(1))

        # Concatenate final forward & backward states of top encoder layer -> [B, hidden_size]
        h_root = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        c_root = torch.cat([c_n[-2], c_n[-1]], dim=-1)
        enc_keys = self.attn_proj(enc_out)
        src_pad_mask = src_ids.eq(PAD_ID)
        return enc_out, enc_keys, src_pad_mask, h_root, c_root

    def _attention_logits(
        self,
        h_t: torch.Tensor,
        enc_out: torch.Tensor,
        enc_keys: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Luong attention context in FP32 (safe under AMP) and return logits [B, V_tree]."""
        scores = torch.bmm(enc_keys, h_t.unsqueeze(2)).squeeze(2).float()  # [B, T_src]
        scores = scores.masked_fill(src_pad_mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1).to(enc_out.dtype)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_out).squeeze(1)  # [B, H]
        attentional = torch.tanh(self.concat_proj(torch.cat([h_t, context], dim=-1)))
        return self.out_proj(self.dropout(attentional))

    def forward(
        self,
        src_ids: torch.Tensor,
        src_lens: torch.Tensor,
        in_toks: torch.Tensor,
        parent_idxs: torch.Tensor,
        prev_idxs: torch.Tensor,
    ) -> torch.Tensor:
        """Batched teacher-forced BFS tree decoding returning logits [B, T_steps, V_tree]."""
        bsz, max_steps = in_toks.shape
        device = src_ids.device
        batch_idx = torch.arange(bsz, device=device)

        enc_out, enc_keys, src_pad_mask, h_root, c_root = self.encode(src_ids, src_lens)
        tok_embs = self.dropout(self.tgt_emb(in_toks))  # [B, T_steps, emb_dim]

        # Store step hidden states in Python lists (step 0 = root) to avoid in-place autograd issues
        h_hist: list[torch.Tensor] = [h_root]
        c_hist: list[torch.Tensor] = [c_root]
        logits_list: list[torch.Tensor] = []

        for step in range(max_steps):
            h_stack = torch.stack(h_hist, dim=1)  # [B, step + 1, H]
            c_stack = torch.stack(c_hist, dim=1)

            h_parent = h_stack[batch_idx, parent_idxs[:, step]]
            h_prev = h_stack[batch_idx, prev_idxs[:, step]]
            c_prev = c_stack[batch_idx, prev_idxs[:, step]]

            cell_in = torch.cat([tok_embs[:, step, :], h_parent], dim=-1)
            h_t, c_t = self.dec_cell(cell_in, (h_prev, c_prev))

            logits_t = self._attention_logits(h_t, enc_out, enc_keys, src_pad_mask)
            h_hist.append(h_t)
            c_hist.append(c_t)
            logits_list.append(logits_t)

        return torch.stack(logits_list, dim=1)

    @torch.no_grad()
    def decode_tree(
        self,
        src_ids: torch.Tensor,
        tree_vocab: TreeVocab,
        max_nodes: int = 256,
        max_children: int = 32,
    ) -> list[Any]:
        """Autoregressively decode a single example into a valid nested LISP syntax tree via BFS queue."""
        device = src_ids.device
        src_lens = torch.tensor([src_ids.size(1)], dtype=torch.long, device=device)
        enc_out, enc_keys, src_pad_mask, h_root, c_root = self.encode(src_ids, src_lens)

        root_children: list[Any] = []
        queue: deque[tuple[list[Any], torch.Tensor, torch.Tensor]] = deque([(root_children, h_root, c_root)])
        total_nodes = 0

        while queue and total_nodes < max_nodes:
            node_list, h_parent, c_parent = queue.popleft()
            h_prev, c_prev = h_parent, c_parent
            prev_tok = torch.tensor([TREE_BOS_ID], dtype=torch.long, device=device)

            for _ in range(max_children):
                if total_nodes >= max_nodes:
                    break
                tok_emb = self.tgt_emb(prev_tok)
                h_t, c_t = self.dec_cell(torch.cat([tok_emb, h_parent], dim=-1), (h_prev, c_prev))
                logits = self._attention_logits(h_t, enc_out, enc_keys, src_pad_mask)
                pred_id = int(logits.argmax(dim=-1).item())
                total_nodes += 1

                if pred_id == TREE_END_ID:
                    break
                if pred_id == TREE_NT_ID:
                    subtree: list[Any] = []
                    node_list.append(subtree)
                    queue.append((subtree, h_t, c_t))
                elif pred_id not in (TREE_PAD_ID, TREE_BOS_ID):
                    tok_str = tree_vocab.itos[pred_id] if pred_id < len(tree_vocab) else "<unk>"
                    node_list.append(tok_str)

                h_prev, c_prev = h_t, c_t
                prev_tok = torch.tensor([pred_id], dtype=torch.long, device=device)

        return root_children


def train_seq2tree(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    epochs: int = 35,
    batch_size: int = 64,
    emb_dim: int = 256,
    hidden_size: int = 256,
    enc_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    grad_clip: float = 5.0,
    resume_ckpt: str | Path | None = None,
    seed: int = 3435,
) -> dict[str, Any]:
    """Train Seq2Tree baseline with Adam, ReduceLROnPlateau, AMP, and full --resume support."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_jsonl(find_split_file(data_dir, "train"))
    dev_raw = load_jsonl(find_split_file(data_dir, "dev"))

    if resume_ckpt is not None and Path(resume_ckpt).exists():
        resumed = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=False)
        src_vocab = Vocab(resumed["vocab"]["src_itos"])
        tree_vocab = TreeVocab(resumed["vocab"]["tree_itos"])
    else:
        resumed = None
        src_vocab = Vocab.build([ex["text"] for ex in train_raw], min_freq=1)
        tree_vocab = TreeVocab.build([ex["short_tree"] for ex in train_raw])

    train_ds = AlgoLispTreeDataset(train_raw, src_vocab, tree_vocab)
    dev_ds = AlgoLispTreeDataset(dev_raw, src_vocab, tree_vocab)
    del train_raw, dev_raw
    gc.collect()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=collate_tree_batch)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_tree_batch)

    config = {
        "emb_dim": emb_dim, "hidden_size": hidden_size, "enc_layers": enc_layers,
        "dropout": dropout, "lr": lr, "batch_size": batch_size,
    }
    model = Seq2TreeModel(len(src_vocab), len(tree_vocab), emb_dim, hidden_size, enc_layers, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=TREE_PAD_ID)

    start_epoch, best_val_loss = 1, math.inf
    history: list[dict[str, Any]] = []

    if resumed is not None:
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scheduler.load_state_dict(resumed["scheduler_state_dict"])
        scaler.load_state_dict(resumed["scaler_state_dict"])
        start_epoch = int(resumed["epoch"]) + 1
        best_val_loss = float(resumed["best_val_loss"])
        history = list(resumed.get("history", []))
        print(f"[RESUME] Seq2Tree from epoch {start_epoch}, best_val={best_val_loss:.4f}")
        del resumed

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[START] Seq2Tree | params={n_params:,} | src_vocab={len(src_vocab)} | tree_vocab={len(tree_vocab)} | device={device}")

    best_path = ckpt_dir / "best_seq2tree.pt"
    last_path = ckpt_dir / "last_seq2tree.pt"

    def _save(p: Path, ep: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": ep,
                "best_val_loss": best_val_loss,
                "config": config,
                "vocab": {"src_itos": src_vocab.itos, "tree_itos": tree_vocab.itos},
                "history": history,
            },
            p,
        )

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum, tr_toks = 0.0, 0
        for batch in tqdm(train_loader, desc=f"Seq2Tree Ep {epoch}/{epochs}"):
            src_ids = batch["src_ids"].to(device, non_blocking=True)
            src_lens = batch["src_lens"]
            in_toks = batch["in_toks"].to(device, non_blocking=True)
            tgt_toks = batch["tgt_toks"].to(device, non_blocking=True)
            parent_idxs = batch["parent_idxs"].to(device, non_blocking=True)
            prev_idxs = batch["prev_idxs"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src_ids, src_lens, in_toks, parent_idxs, prev_idxs)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_toks.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            n_tok = int(tgt_toks.ne(TREE_PAD_ID).sum().item())
            tr_loss_sum += float(loss.item()) * n_tok
            tr_toks += n_tok

        # Validation pass
        model.eval()
        val_loss_sum, val_correct, val_toks = 0.0, 0, 0
        with torch.no_grad():
            for batch in dev_loader:
                src_ids = batch["src_ids"].to(device, non_blocking=True)
                src_lens = batch["src_lens"]
                in_toks = batch["in_toks"].to(device, non_blocking=True)
                tgt_toks = batch["tgt_toks"].to(device, non_blocking=True)
                parent_idxs = batch["parent_idxs"].to(device, non_blocking=True)
                prev_idxs = batch["prev_idxs"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(src_ids, src_lens, in_toks, parent_idxs, prev_idxs)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_toks.reshape(-1))

                non_pad = tgt_toks.ne(TREE_PAD_ID)
                n_tok = int(non_pad.sum().item())
                val_loss_sum += float(loss.item()) * n_tok
                val_correct += int((logits.argmax(dim=-1).eq(tgt_toks) & non_pad).sum().item())
                val_toks += n_tok

        tr_loss = tr_loss_sum / max(tr_toks, 1)
        val_loss = val_loss_sum / max(val_toks, 1)
        val_acc = val_correct / max(val_toks, 1)
        scheduler.step(val_loss)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_sec = time.perf_counter() - t0

        history.append({"epoch": epoch, "train_loss": round(tr_loss, 5), "val_loss": round(val_loss, 5), "val_tok_acc": round(val_acc, 5), "lr": cur_lr})
        print(f"Epoch {epoch:02d} | train={tr_loss:.4f} | val={val_loss:.4f} | tok_acc={val_acc:.4f} | lr={cur_lr:.2e} | {ep_sec:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save(best_path, epoch)
            print(f"  -> New best Seq2Tree: {best_path.name} (val_loss={best_val_loss:.4f})")
        _save(last_path, epoch)

    (ckpt_dir / "history_seq2tree.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_ckpt": str(best_path), "last_ckpt": str(last_path), "best_val_loss": best_val_loss}


def evaluate_seq2tree(
    ckpt_path: str | Path,
    data_dir: str | Path,
    orig_dir: str | Path,
    results_dir: str | Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Decode test trees with Seq2Tree and evaluate on both strict_full (Paper 0.858†) and paper_matched."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    src_vocab = Vocab(ckpt["vocab"]["src_itos"])
    tree_vocab = TreeVocab(ckpt["vocab"]["tree_itos"])

    model = Seq2TreeModel(
        len(src_vocab), len(tree_vocab), cfg["emb_dim"], cfg["hidden_size"], cfg["enc_layers"], cfg["dropout"]
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()

    test_data = load_jsonl(find_split_file(data_dir, "test"))[:limit]
    preds: list[list[str]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ex in tqdm(test_data, desc="Decoding Seq2Tree"):
        src_t = torch.tensor([src_vocab.encode(ex["text"])], dtype=torch.long, device=device)
        pred_tree = model.decode_tree(src_t, tree_vocab)
        preds.append(flatten(pred_tree))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_txt = results_dir / "seq2tree_pred.txt"
    out_txt.write_text("\n".join(" ".join(p) for p in preds) + "\n", encoding="utf-8")
    timing = {"total_time_sec": round(elapsed, 2), "ms_per_example": round(1000.0 * elapsed / max(len(preds), 1), 2)}

    # Evaluate using author's AlgoLisp executor
    orig_path = str(Path(orig_dir).resolve())
    if orig_path not in sys.path:
        sys.path.insert(0, orig_path)
    from evaluation import executor  # type: ignore[import-not-found]

    gt_list = [flatten(ex["short_tree"]) for ex in test_data]
    schemas = [list(ex["args"].items()) for ex in test_data]

    strict_c = strict_em = strict_ac = strict_syn = strict_run = strict_t = 0
    paper_n = paper_c = paper_em = paper_ac = paper_syn = paper_run = paper_t = 0

    for i in tqdm(range(len(test_data)), desc="Executing Seq2Tree"):
        gs = executor.evaluate_code(gt_list[i] + [")"] * 10, schemas[i], test_data[i]["tests"], executor.get_executor())
        gt_valid = gs["tests-executed"] > 0 and gs["tests-executed"] == gs["tests-passed"]
        is_em = preds[i] == gt_list[i]

        if is_em:
            ps = gs
        else:
            ps = executor.evaluate_code(preds[i] + [")"] * 10, schemas[i], test_data[i]["tests"], executor.get_executor())

        te, tp = ps["tests-executed"], ps["tests-passed"]
        is_c = int(te > 0 and te == tp)
        is_ac = int(is_c != 0 or (te > 1 and (tp / te) >= 0.5))

        strict_t += te; strict_c += is_c; strict_em += int(is_em); strict_ac += is_ac
        strict_syn += ps["syntax-error"]; strict_run += ps["runtime-exception"]
        if gt_valid:
            paper_n += 1; paper_t += te; paper_c += is_c; paper_em += int(is_em); paper_ac += is_ac
            paper_syn += ps["syntax-error"]; paper_run += ps["runtime-exception"]
        if (i + 1) % 500 == 0:
            gc.collect()

    n = len(test_data)
    summary = {
        "timing": timing,
        "paper_matched": {
            "programs_evaluated": paper_n,
            "accuracy": paper_c / paper_n if paper_n else 0.0,
            "exact_match_accuracy": paper_em / paper_n if paper_n else 0.0,
            "sdc": paper_c - paper_em,
            "almost_correct_only": paper_ac - paper_c,
            "syntax_error_freq": paper_syn / paper_t if paper_t else 0.0,
            "runtime_exception_freq": paper_run / paper_t if paper_t else 0.0,
        },
        "strict_full_paper_table1_target_0.858": {
            "programs_evaluated": n,
            "accuracy": strict_c / n if n else 0.0,
            "exact_match_accuracy": strict_em / n if n else 0.0,
            "syntax_error_freq": strict_syn / strict_t if strict_t else 0.0,
            "runtime_exception_freq": strict_run / strict_t if strict_t else 0.0,
        },
    }
    (results_dir / "metrics_seq2tree.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Seq2Tree baseline on AlgoLisp.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--orig-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    res = train_seq2tree(args.data_dir, args.ckpt_dir, epochs=args.epochs, batch_size=args.batch_size, resume_ckpt=args.resume)
    evaluate_seq2tree(res["best_ckpt"], args.data_dir, args.orig_dir, args.results_dir)


if __name__ == "__main__":
    main()
