"""Train AutoCoder From-Scratch (VAC or GAC) on AlgoLisp with custom LabelSmoothingLoss, Noam LR, AMP & --resume."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# Allow running directly as `python replication_scratch/train.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config import get_config, get_weights_file_path
from dataset import PAD_ID, build_dataloaders, make_src_mask, make_tgt_mask
from model import Transformer, build_transformer, count_parameters


class LabelSmoothingLoss(nn.Module):
    """Label Smoothing Cross-Entropy implemented from scratch (matches OpenNMT-py).

    Constructs the explicit target distribution per non-pad position:
      - true class:     1.0 - smoothing
      - pad class:      0.0
      - other V-2 cls:  smoothing / (V - 2)
    """

    def __init__(self, vocab_size: int, pad_id: int = PAD_ID, smoothing: float = 0.1) -> None:
        super().__init__()
        assert 0.0 <= smoothing < 1.0, "smoothing must lie in [0, 1)"
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute mean token-level smoothed cross-entropy over non-pad targets.

        Args:
            logits: [N, V] raw unnormalized scores
            target: [N] integer token IDs
        """
        log_probs = F.log_softmax(logits.float(), dim=-1)  # [N, V] in FP32 for numerical stability
        non_pad = target.ne(self.pad_id)

        fill_val = self.smoothing / max(self.vocab_size - 2, 1)
        smooth_dist = torch.full_like(log_probs, fill_val)
        smooth_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        smooth_dist[:, self.pad_id] = 0.0
        smooth_dist = smooth_dist * non_pad.unsqueeze(1).float()

        token_losses = -(smooth_dist * log_probs).sum(dim=-1)
        return token_losses.sum() / non_pad.sum().clamp(min=1).float()


class NoamScheduler:
    """Vaswani / OpenNMT Noam learning rate schedule implemented from scratch."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int = 512,
        warmup_steps: int = 8000,
        lr_init: float = 2.0,
    ) -> None:
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.lr_init = lr_init

    def lr_at(self, step: int) -> float:
        s = max(step, 1)
        return self.lr_init * (self.d_model ** -0.5) * min(s ** -0.5, s * (self.warmup_steps ** -1.5))

    def step(self, global_step: int) -> float:
        lr = self.lr_at(global_step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


@torch.no_grad()
def evaluate_validation(
    model: Transformer,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Compute validation token-weighted loss and teacher-forced token accuracy."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for batch in loader:
        src_ids = batch["src_ids"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)
        src_mask = make_src_mask(src_ids)
        tgt_mask = make_tgt_mask(tgt_in)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src_ids, tgt_in, src_mask, tgt_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        non_pad = tgt_out.ne(PAD_ID)
        n_tok = int(non_pad.sum().item())
        total_loss += float(loss.item()) * n_tok
        total_correct += int((logits.argmax(dim=-1).eq(tgt_out) & non_pad).sum().item())
        total_tokens += n_tok

    return total_loss / max(total_tokens, 1), total_correct / max(total_tokens, 1)


def save_checkpoint(
    path: Path,
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    config: dict[str, Any],
    src_itos: list[str],
    tgt_itos: list[str],
    history: list[dict[str, Any]],
) -> None:
    """Persist full training state so runs can resume cleanly across Kaggle/Colab sessions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "config": config,
            "vocab": {"src_itos": src_itos, "tgt_itos": tgt_itos},
            "history": history,
        },
        path,
    )


def train_scratch(
    variant: str,
    data_dir: str | Path,
    ckpt_dir: str | Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    accum_steps: int | None = None,
    use_buckets: bool = True,
    num_workers: int = 2,
    resume_ckpt: str | Path | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Train from-scratch VAC or GAC Transformer on AlgoLisp."""
    cfg = get_config(variant)
    if epochs is not None:
        cfg["num_epochs"] = epochs
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    if accum_steps is not None:
        cfg["accum_steps"] = accum_steps
    if seed is not None:
        cfg["seed"] = seed

    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = ckpt_dir / "vocab.json"

    resumed: dict[str, Any] | None = None
    if resume_ckpt is not None and Path(resume_ckpt).exists():
        resumed = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=False)
        vocab_path.write_text(json.dumps(resumed["vocab"], indent=2), encoding="utf-8")

    train_loader, dev_loader, src_vocab, tgt_vocab, train_sampler = build_dataloaders(
        data_dir=data_dir,
        batch_size=int(cfg["batch_size"]),
        num_workers=num_workers,
        vocab_path=vocab_path,
        use_bucket_sampler=use_buckets,
        bucket_mult=int(cfg["bucket_mult"]),
        seed=int(cfg["seed"]),
    )

    model = build_transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        src_seq_len=int(cfg["max_seq_len"]),
        tgt_seq_len=int(cfg["max_seq_len"]),
        d_model=int(cfg["d_model"]),
        N=int(cfg["N"]),
        h=int(cfg["h"]),
        dropout=float(cfg["dropout"]),
        d_ff=int(cfg["d_ff"]),
        use_aoa=bool(cfg["use_aoa"]),
        pad_id=PAD_ID,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        betas=(float(cfg["adam_beta1"]), float(cfg["adam_beta2"])),
        eps=float(cfg["adam_eps"]),
    )
    scheduler = NoamScheduler(
        optimizer, d_model=int(cfg["d_model"]), warmup_steps=int(cfg["warmup_steps"]), lr_init=float(cfg["lr_init"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = LabelSmoothingLoss(len(tgt_vocab), pad_id=PAD_ID, smoothing=float(cfg["label_smoothing"]))

    start_epoch = 1
    global_step = 0
    best_val_loss = math.inf
    history: list[dict[str, Any]] = []

    if resumed is not None:
        model.load_state_dict(resumed["model_state_dict"])
        optimizer.load_state_dict(resumed["optimizer_state_dict"])
        scaler.load_state_dict(resumed["scaler_state_dict"])
        start_epoch = int(resumed["epoch"]) + 1
        global_step = int(resumed["global_step"])
        best_val_loss = float(resumed["best_val_loss"])
        history = list(resumed.get("history", []))
        print(f"[RESUME] {resume_ckpt} -> epoch={start_epoch}, step={global_step}, best_val={best_val_loss:.4f}")
        del resumed

    best_path = get_weights_file_path(ckpt_dir, cfg["variant"], "best")
    last_path = get_weights_file_path(ckpt_dir, cfg["variant"], "last")
    total_epochs = int(cfg["num_epochs"])
    accum = int(cfg["accum_steps"])

    print(
        f"[START] Scratch {cfg['variant'].upper()} | params={count_parameters(model):,} | "
        f"device={device} | epochs={start_epoch}..{total_epochs} | "
        f"batch={cfg['batch_size']}x{accum} | buckets={use_buckets}"
    )

    for epoch in range(start_epoch, total_epochs + 1):
        ep_t0 = time.perf_counter()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_tokens = 0
        num_batches = len(train_loader)

        pbar = tqdm(enumerate(train_loader, 1), total=num_batches, desc=f"Scratch {cfg['variant'].upper()} Ep {epoch}/{total_epochs}")
        for step_idx, batch in pbar:
            src_ids = batch["src_ids"].to(device, non_blocking=True)
            tgt_in = batch["tgt_in"].to(device, non_blocking=True)
            tgt_out = batch["tgt_out"].to(device, non_blocking=True)
            src_mask = make_src_mask(src_ids)
            tgt_mask = make_tgt_mask(tgt_in)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src_ids, tgt_in, src_mask, tgt_mask)
                raw_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled_loss = raw_loss / accum

            scaler.scale(scaled_loss).backward()
            n_tok = int(tgt_out.ne(PAD_ID).sum().item())
            train_loss_sum += float(raw_loss.item()) * n_tok
            train_tokens += n_tok

            if (step_idx % accum == 0) or (step_idx == num_batches):
                global_step += 1
                lr = scheduler.step(global_step)
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if global_step % 50 == 0:
                    pbar.set_postfix(loss=f"{raw_loss.item():.4f}", lr=f"{lr:.2e}", step=global_step)

        train_loss = train_loss_sum / max(train_tokens, 1)
        val_loss, val_tok_acc = evaluate_validation(model, dev_loader, criterion, device, use_amp)
        ep_sec = time.perf_counter() - ep_t0
        cur_lr = scheduler.lr_at(global_step)

        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_tok_acc": round(val_tok_acc, 5),
                "lr": cur_lr,
                "epoch_sec": round(ep_sec, 1),
            }
        )
        print(
            f"Epoch {epoch:03d} | step={global_step} | train={train_loss:.4f} | "
            f"val={val_loss:.4f} | tok_acc={val_tok_acc:.4f} | lr={cur_lr:.2e} | {ep_sec:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                best_path, model, optimizer, scaler, epoch, global_step,
                best_val_loss, cfg, src_vocab.itos, tgt_vocab.itos, history,
            )
            print(f"  -> New best: {best_path.name} (val_loss={best_val_loss:.4f})")

        save_checkpoint(
            last_path, model, optimizer, scaler, epoch, global_step,
            best_val_loss, cfg, src_vocab.itos, tgt_vocab.itos, history,
        )

    (ckpt_dir / f"history_{cfg['variant']}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_ckpt": str(best_path), "last_ckpt": str(last_path), "best_val_loss": best_val_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train from-scratch AutoCoder (VAC or GAC) on AlgoLisp.")
    parser.add_argument("--variant", choices=["vac", "gac"], default="vac")
    parser.add_argument("--data-dir", required=True, help="Directory containing AlgoLisp train/dev/test .jsonl(.gz)")
    parser.add_argument("--ckpt-dir", required=True, help="Directory to save checkpoints and training history")
    parser.add_argument("--epochs", type=int, default=None, help="Override default 80 epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override default batch size (100 VAC / 90 GAC)")
    parser.add_argument("--accum-steps", type=int, default=None, help="Override gradient accumulation steps (default 2)")
    parser.add_argument("--no-buckets", action="store_true", help="Disable LengthBucketBatchSampler")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", default=None, help="Path to last_{variant}.pt to resume training")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    train_scratch(
        variant=args.variant,
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        use_buckets=not args.no_buckets,
        num_workers=args.num_workers,
        resume_ckpt=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
