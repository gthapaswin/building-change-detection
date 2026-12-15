"""Train a change-detection model with a plain PyTorch loop.

Run from the repo root, e.g.:  python src/train.py --model early --run-name model_a
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from dataset import LevirCDDataset
from evaluate import change_scores, pick_device
from losses import BCEDiceLoss
from models import build_model

CONFIG = {
    "model": "early",
    "epochs": 100,          # the dataset is small (445 tiles), so many short epochs
    "batch_size": 8,
    "crop_size": 512,
    "lr": 3e-4,
    # Train masks are 4.59% change -> 95.41 / 4.59 = 20.8 negatives per positive.
    # We use its square root (~4.5): the full ratio tends to over-predict change, and
    # the Dice term already counteracts the imbalance.
    "pos_weight": 4.5,
    "seed": 42,
    "num_workers": 4,
    "max_minutes": 110,     # stop early if a run would break the 2-hour budget
    "max_shift": 0,         # --shift-aug sets 8: move the after image 0-8 px during training
}


def seed_everything(seed: int) -> None:
    """Fix every random number generator we use, so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own fixed numpy/random seed (augmentations use them)."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def parse_config() -> tuple[dict, argparse.Namespace]:
    """Start from CONFIG and override the keys given on the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["early", "siamese"], default=CONFIG["model"])
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--shift-aug", action="store_true", help="misregistration-aware augmentation (Phase 4)")
    parser.add_argument("--limit", type=int, help="use only the first N tiles per split (quick local check)")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    config = dict(CONFIG, model=args.model)
    if args.shift_aug:
        config["max_shift"] = 8
    for key in ["epochs", "batch_size", "num_workers"]:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    return config, args


def main() -> None:
    """Train, validate every epoch, keep the checkpoint with the best validation F1."""
    config, args = parse_config()
    seed_everything(config["seed"])
    device = pick_device()
    use_amp = device.type == "cuda"  # mixed precision: faster and lighter on a CUDA GPU
    if device.type != "cuda":
        config["num_workers"] = 0  # local runs on macOS: DataLoader workers hang at exit
    run_dir = Path(args.checkpoint_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.results_dir) / f"{args.run_name}_train_log.csv"

    train_set = LevirCDDataset(args.data_root, "train", config["crop_size"], augment=True,
                               max_shift=config["max_shift"])
    val_set = LevirCDDataset(args.data_root, "val")  # full 1024x1024 tiles, no augmentation
    if args.limit:
        train_set, val_set = Subset(train_set, range(args.limit)), Subset(val_set, range(args.limit))
    loader_args = {"num_workers": config["num_workers"], "worker_init_fn": seed_worker,
                   "pin_memory": use_amp, "persistent_workers": config["num_workers"] > 0}
    train_loader = DataLoader(train_set, config["batch_size"], shuffle=True, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, batch_size=1, **loader_args)

    model = build_model(config["model"]).to(device)
    criterion = BCEDiceLoss(config["pos_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)  # rescales the loss so fp16 gradients don't underflow
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    best_f1, log, start = -1.0, [], time.time()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        for pre, post, mask in train_loader:
            pre, post, mask = pre.to(device), post.to(device), mask.to(device)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(pre, post), mask)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        val = change_scores(model, val_loader, device)
        minutes = (time.time() - start) / 60
        log.append({"epoch": epoch, "train_loss": np.mean(losses), **{f"val_{k}": v for k, v in val.items()},
                    "lr": optimizer.param_groups[0]["lr"], "minutes": minutes})
        pd.DataFrame(log).to_csv(log_path, index=False, float_format="%.5f")
        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            torch.save(model.state_dict(), run_dir / "best.pt")
            config.update(best_epoch=epoch, best_val_f1=best_f1)
            (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val F1 {val['f1']:.4f}  "
              f"best {best_f1:.4f}  {minutes:.1f} min", flush=True)
        if minutes > config["max_minutes"]:
            print("time budget reached, stopping early")
            break


if __name__ == "__main__":
    main()
