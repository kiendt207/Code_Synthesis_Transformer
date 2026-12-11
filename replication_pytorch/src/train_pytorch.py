"""Train AutoCoder VAC or GAC (PyTorch nn.Transformer) on AlgoLisp with Noam LR, AMP, and --resume."""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import PAD_ID, build_dataloaders, create_transformer_masks
from model_pytorch import AutoCoderPyTorchLib, count_parameters


def compute_noam_lr(step: int, d_model: int, warmup_steps: int, lr_init: float = 2.0) -> float:
    """Compute OpenNMT/Vaswani Noam learning rate schedule."""
    step = max(step, 1)
    return lr_init * (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Apply learning rate to all parameter groups."""
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def evaluate_loss_and_tok_acc(
    model: AutoCoderPyTorchLib,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Compute token-averaged validation loss and token-level accuracy on dev set."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for batch in loader:
        src_ids = batch["src_ids"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)
        tgt_mask, src_pad_mask, tgt_pad_mask = create_transformer_masks(src_ids, tgt_in)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src_ids, tgt_in, tgt_mask, src_pad_mask, tgt_pad_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        non_pad = tgt_out.ne(PAD_ID)
        n_tok = int(non_pad.sum().item())
        total_loss += float(loss.item()) * n_tok
        total_correct += int((logits.argmax(dim=-1).eq(tgt_out) & non_pad).sum().item())
        total_tokens += n_tok

    avg_loss = total_loss / max(total_tokens, 1)
    tok_acc = total_correct / max(total_tokens, 1)
    return avg_loss, tok_acc


def save_checkpoint(
    path: Path,
    model: AutoCoderPyTorchLib,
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
    """Save full resumable training state (model, optimizer, scaler, step, config, vocab)."""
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


def train_autocoder(
    data_dir: str | Path,
    ckpt_dir: str | Path,
    variant: str = "vac",
    epochs: int = 80,
    batch_size: int = 100,
    accum_steps: int = 2,
    d_model: int = 512,
    nhead: int = 8,
    num_layers: int = 6,
    d_ff: int = 2048,
    dropout: float = 0.1,
    label_smoothing: float = 0.1,
    lr_init: float = 2.0,
    warmup_steps: int = 8000,
    grad_clip: float = 1.0,
    resume_ckpt: str | Path | None = None,
    seed: int = 3435,
) -> dict[str, Any]:
    """Train VAC or GAC end-to-end with automatic checkpointing and seamless --resume."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_aoa = variant.lower() == "gac"
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Restore exact vocabulary from checkpoint when resuming
    vocab_path = ckpt_dir / "vocab.json"
    if resume_ckpt is not None and Path(resume_ckpt).exists():
        resumed = torch.load(Path(resume_ckpt), map_location="cpu", weights_only=False)
        vocab_path.write_text(json.dumps(resumed["vocab"], indent=2), encoding="utf-8")
    else:
        resumed = None

    train_loader, dev_loader, src_vocab, tgt_vocab = build_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=2, vocab_path=vocab_path
    )

    config = {
        "variant": variant.lower(),
        "use_aoa": use_aoa,
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
        "d_ff": d_ff,
        "dropout": dropout,
        "label_smoothing": label_smoothing,
        "lr_init": lr_init,
        "warmup_steps": warmup_steps,
        "batch_size": batch_size,
        "accum_steps": accum_steps,
    }

    model = AutoCoderPyTorchLib(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_layers,
        num_decoder_layers=num_layers,
        dim_feedforward=d_ff,
        dropout=dropout,
        use_aoa=use_aoa,
        pad_id=PAD_ID,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.998), eps=1e-9)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=label_smoothing)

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
        print(
            f"[RESUME] Loaded {resume_ckpt} -> continuing from epoch {start_epoch}, "
            f"step {global_step}, best_val_loss={best_val_loss:.4f}"
        )
        del resumed

    print(
        f"[START] {variant.upper()} | params={count_parameters(model):,} | device={device} | "
        f"AMP={use_amp} | epochs={start_epoch}..{epochs} | batch={batch_size}x{accum_steps}"
    )

    last_path = ckpt_dir / f"last_{variant.lower()}.pt"
    best_path = ckpt_dir / f"best_{variant.lower()}.pt"

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum = 0.0
        train_tokens = 0
        num_batches = len(train_loader)

        pbar = tqdm(enumerate(train_loader, 1), total=num_batches, desc=f"{variant.upper()} Ep {epoch}/{epochs}")
        for step_idx, batch in pbar:
            src_ids = batch["src_ids"].to(device, non_blocking=True)
            tgt_in = batch["tgt_in"].to(device, non_blocking=True)
            tgt_out = batch["tgt_out"].to(device, non_blocking=True)
            tgt_mask, src_pad_mask, tgt_pad_mask = create_transformer_masks(src_ids, tgt_in)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src_ids, tgt_in, tgt_mask, src_pad_mask, tgt_pad_mask)
                raw_loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled_loss = raw_loss / accum_steps

            scaler.scale(scaled_loss).backward()

            n_tok = int(tgt_out.ne(PAD_ID).sum().item())
            train_loss_sum += float(raw_loss.item()) * n_tok
            train_tokens += n_tok

            if (step_idx % accum_steps == 0) or (step_idx == num_batches):
                global_step += 1
                lr = compute_noam_lr(global_step, d_model, warmup_steps, lr_init)
                set_optimizer_lr(optimizer, lr)

                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if global_step % 50 == 0:
                    pbar.set_postfix(loss=f"{raw_loss.item():.4f}", lr=f"{lr:.2e}", step=global_step)

        train_loss = train_loss_sum / max(train_tokens, 1)
        val_loss, val_tok_acc = evaluate_loss_and_tok_acc(model, dev_loader, criterion, device, use_amp)
        ep_sec = time.perf_counter() - ep_t0
        cur_lr = compute_noam_lr(max(global_step, 1), d_model, warmup_steps, lr_init)

        rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_tok_acc": round(val_tok_acc, 5),
            "lr": cur_lr,
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:03d} | step={global_step} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_tok_acc={val_tok_acc:.4f} | lr={cur_lr:.2e} | {ep_sec:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                best_path, model, optimizer, scaler, epoch, global_step,
                best_val_loss, config, src_vocab.itos, tgt_vocab.itos, history,
            )
            print(f"  -> New best checkpoint saved: {best_path.name} (val_loss={best_val_loss:.4f})")

        save_checkpoint(
            last_path, model, optimizer, scaler, epoch, global_step,
            best_val_loss, config, src_vocab.itos, tgt_vocab.itos, history,
        )

    (ckpt_dir / f"history_{variant.lower()}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"best_ckpt": str(best_path), "last_ckpt": str(last_path), "best_val_loss": best_val_loss, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AutoCoder VAC/GAC with PyTorch nn.Transformer.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--variant", choices=["vac", "gac"], default="vac")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train_autocoder(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        resume_ckpt=args.resume,
    )


if __name__ == "__main__":
    main()
