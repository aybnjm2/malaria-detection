import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from custom_cnn import CustomCNN
from data import get_dataloaders
from models import build_pretrained, get_param_groups, set_train_mode


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """Focal loss binaire : reduit le poids des exemples faciles (gamma=2)."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return ((1 - torch.exp(-bce)) ** self.gamma * bce).mean()


def get_model(args):
    if args.model == "custom":
        return CustomCNN(use_se=not args.no_se, dropout=args.dropout)
    return build_pretrained(args.model, freeze_backbone=(args.regime == "frozen"),
                            drop_rate=args.dropout)


def get_optimizer(model, args):
    if args.model == "custom":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return torch.optim.AdamW(get_param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay))


def get_scheduler(optimizer, epochs, warmup_epochs=1):
    """Warmup lineaire puis cosine annealing."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, args, use_amp):
    if args.model == "custom":
        model.train()
    else:
        set_train_mode(model, freeze_backbone=(args.regime == "frozen"))

    total, n = 0.0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs).squeeze(1)
            loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * imgs.size(0)
        n += imgs.size(0)
    return total / n


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp):
    model.eval()
    total, n = 0.0, 0
    all_probs, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs).squeeze(1)
        logits = logits.float()
        total += criterion(logits, labels).item() * imgs.size(0)
        n += imgs.size(0)
        all_probs.append(torch.sigmoid(logits).cpu())
        all_labels.append(labels.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return {"loss": total / n,
            "auc_pr": float(average_precision_score(labels, probs)),
            "auc_roc": float(roc_auc_score(labels, probs))}


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    if args.model == "custom":
        args.regime = "scratch"
    if args.image_size is None:
        args.image_size = 96 if args.model == "custom" else 224
    if args.epochs is None:
        args.epochs = 10 if args.regime == "frozen" else 30

    run = f"{args.model}_{args.regime}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    print(f"[run] {run} | device={device} | image_size={args.image_size} | epochs={args.epochs}")

    train_loader, val_loader, _ = get_dataloaders(
        args.splits_dir, image_size=args.image_size, batch_size=args.batch_size,
        num_workers=args.num_workers, train_pos_ratio=args.train_pos_ratio, seed=args.seed)

    model = get_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] parametres : {n_params/1e6:.3f} M")

    criterion = FocalLoss() if args.loss == "focal" else nn.BCEWithLogitsLoss()
    optimizer = get_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # early stopping sur l'AUC-PR de validation
    history, best_ap, best_epoch, bad_epochs = [], -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer,
                                     scaler, device, args, use_amp)
        val = validate(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss,
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val['loss']:.4f} | "
              f"val_AUC-PR {val['auc_pr']:.4f} | val_AUC-ROC {val['auc_roc']:.4f} | "
              f"{time.time() - t0:.0f}s")

        if val["auc_pr"] > best_ap:
            best_ap, best_epoch, bad_epochs = val["auc_pr"], epoch, 0
            torch.save({"model_state": model.state_dict(), "args": vars(args),
                        "best_val_auc_pr": best_ap, "epoch": epoch},
                       out / "checkpoints" / f"{run}.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[early stopping] pas d'amelioration depuis {args.patience} epochs")
                break

    with open(out / "metrics" / f"{run}_history.json", "w") as f:
        json.dump({"run": run, "n_params": n_params, "best_epoch": best_epoch,
                   "best_val_auc_pr": best_ap, "history": history}, f, indent=2)
    print(f"[done] meilleur epoch = {best_epoch} | val AUC-PR = {best_ap:.4f}")


def parse_args():
    p = argparse.ArgumentParser(description="Entrainement : DenseNet121 / EfficientNet-B0 / CNN perso")
    p.add_argument("--model", required=True, choices=["densenet121", "efficientnet_b0", "custom"])
    p.add_argument("--regime", default="finetune", choices=["frozen", "finetune"],
                   help="ignore pour le modele custom (toujours depuis zero)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffixe du nom de run (ex. ablations)")
    p.add_argument("--splits_dir", default="data/splits")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--image_size", type=int, default=None, help="defaut : 224 (pre-entraines), 96 (custom)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--train_pos_ratio", type=float, default=None,
                   help="simule un desequilibre (ex. 0.05 = 5 pour cent d'infectees)")
    p.add_argument("--epochs", type=int, default=None, help="defaut : 10 (frozen), 30 sinon")
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr", type=float, default=1e-3, help="custom")
    p.add_argument("--lr_backbone", type=float, default=1e-4, help="pre-entraines")
    p.add_argument("--lr_head", type=float, default=1e-3, help="pre-entraines")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--loss", default="bce", choices=["bce", "focal"])
    p.add_argument("--no_se", action="store_true", help="CNN perso : sans Squeeze-and-Excitation")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())