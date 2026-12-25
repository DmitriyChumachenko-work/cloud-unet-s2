"""Training loop with validation, best-checkpoint saving and a CSV log."""
import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from .metrics import confusion, dice_bce_loss, scores
from .model import UNet


def evaluate(model, loader, device="cpu"):
    model.eval()
    tot = [0, 0, 0, 0]
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for x, y, v in loader:
            x, y, v = x.to(device), y.to(device), v.to(device)
            logits = model(x)
            loss_sum += float(dice_bce_loss(logits, y, v)) * len(x)
            n += len(x)
            tot = [a + b for a, b in zip(tot, confusion(logits, y, v))]
    return {"loss": loss_sum / max(n, 1), **scores(*tot)}


def fit(train_ds, val_ds, out_dir, epochs=20, batch=16, lr=1e-3, base=16, in_ch=4,
        device=None, workers=0, log=print, seed=0):
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    model = UNet(in_ch=in_ch, base=base).to(device, memory_format=torch.channels_last)  # faster on a CPU
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, -(-len(train_ds) // batch)))
    tl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers, drop_last=len(train_ds) > batch)
    vl = DataLoader(val_ds, batch_size=batch, num_workers=workers)
    best, history = -1.0, []
    log(f"{model.n_params():,} parameters on {device}; {len(train_ds)} train / {len(val_ds)} val patches")
    for ep in range(1, epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for x, y, v in tl:
            x, y, v = x.to(device, memory_format=torch.channels_last), y.to(device), v.to(device)
            opt.zero_grad()
            loss = dice_bce_loss(model(x), y, v)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss.detach()) * len(x)
        m = evaluate(model, vl, device)
        row = {"epoch": ep, "train_loss": run / len(train_ds), **{f"val_{k}": v for k, v in m.items()},
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        log(f"epoch {ep:3d}  train {row['train_loss']:.3f}  val loss {m['loss']:.3f}  "
            f"IoU {m['iou']:.3f}  F1 {m['f1']:.3f}  acc {m['accuracy']:.3f}  ({row['seconds']}s)")
        if m["iou"] > best:
            best = m["iou"]
            torch.save({"state_dict": model.state_dict(), "base": base, "in_ch": in_ch, "epoch": ep,
                        "val": m}, os.path.join(out_dir, "best.pt"))
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    return history


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = UNet(in_ch=ck["in_ch"], base=ck["base"])
    model.load_state_dict(ck["state_dict"])
    return model.eval().to(device)
