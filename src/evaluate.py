import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, matthews_corrcoef, roc_auc_score,
                             roc_curve)

from custom_cnn import CustomCNN
from data import get_dataloaders
from models import build_pretrained


# Chargement du modele et predictions
def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    if a["model"] == "custom":
        model = CustomCNN(use_se=not a["no_se"], dropout=a["dropout"])
    else:
        model = build_pretrained(a["model"], freeze_backbone=False, pretrained=False,
                                 drop_rate=a["dropout"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), a


@torch.no_grad()
def predict(model, loader, device):
    probs, labels = [], []
    for imgs, y in loader:
        logits = model(imgs.to(device)).squeeze(1)
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy().astype(int)


# Metriques
def choose_threshold(probs, labels, target_sens=0.95):
    """Seuil le plus eleve (donc meilleure specificite) qui atteint la
    sensibilite cible sur la validation."""
    fpr, tpr, thr = roc_curve(labels, probs)
    idx = np.argmax(tpr >= target_sens)
    return float(min(thr[idx], 1.0))


def classification_metrics(probs, labels, thr):
    preds = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return {"threshold": float(thr), "sensitivity": float(sens), "specificity": float(spec),
            "precision": float(prec), "f1": float(f1), "accuracy": float((tp + tn) / len(labels)),
            "mcc": float(matthews_corrcoef(labels, preds)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def ranking_metrics(probs, labels):
    return {"auc_roc": float(roc_auc_score(labels, probs)),
            "auc_pr": float(average_precision_score(labels, probs))}


def calibration(probs, labels, n_bins=15):
    """ECE sur la probabilite de la classe positive + donnees de fiabilite."""
    edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.clip(np.digitize(probs, edges[1:-1]), 0, n_bins - 1)
    ece, conf, acc, count = 0.0, [], [], []
    for b in range(n_bins):
        m = bin_ids == b
        count.append(int(m.sum()))
        if m.sum() == 0:
            conf.append(None)
            acc.append(None)
            continue
        c, a = float(probs[m].mean()), float(labels[m].mean())
        conf.append(c)
        acc.append(a)
        ece += m.mean() * abs(a - c)
    return {"ece": float(ece), "brier": float(brier_score_loss(labels, probs)),
            "bins": {"confidence": conf, "accuracy": acc, "count": count}}


def bootstrap_ci(probs, labels, thr, n_boot=1000, seed=0):
    """IC a 95 % (percentiles) par bootstrap des echantillons de test."""
    rng = np.random.default_rng(seed)
    n, store = len(labels), {"auc_pr": [], "auc_roc": [], "sensitivity": [], "specificity": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y, p = labels[idx], probs[idx]
        if y.sum() in (0, n):
            continue
        cm = classification_metrics(p, y, thr)
        store["auc_pr"].append(average_precision_score(y, p))
        store["auc_roc"].append(roc_auc_score(y, p))
        store["sensitivity"].append(cm["sensitivity"])
        store["specificity"].append(cm["specificity"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in store.items()}


def full_report(probs, labels, thr_default, thr_tuned):
    return {**ranking_metrics(probs, labels),
            "at_default_threshold": classification_metrics(probs, labels, thr_default),
            "at_tuned_threshold": classification_metrics(probs, labels, thr_tuned),
            "calibration": calibration(probs, labels)}


# Complexite
def complexity(model, image_size, device, n_runs=50):
    from torch.utils.flop_counter import FlopCounterMode

    cpu_model = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        cpu_model(x)
    out = {"n_params": int(sum(p.numel() for p in model.parameters())),
           "gflops": fc.get_total_flops() / 1e9}   # 1 MAC = 2 FLOPs

    def latency(m, xin, sync):
        with torch.no_grad():
            for _ in range(10):
                m(xin)
            if sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_runs):
                m(xin)
            if sync:
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n_runs * 1000

    out["latency_ms_cpu"] = latency(cpu_model, x, sync=False)
    if device.type == "cuda":
        out["latency_ms_gpu"] = latency(model, x.to(device), sync=True)
    return out


# Evaluation d'un run
def evaluate_run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    model, a = load_model(out / "checkpoints" / f"{args.run}.pt", device)
    size = a["image_size"]
    print(f"[eval] {args.run} | image_size={size} | device={device}")

    _, val_loader, test_loader = get_dataloaders(
        args.splits_dir, image_size=size, batch_size=args.batch_size,
        num_workers=args.num_workers, test_pos_ratio=args.test_pos_ratio, seed=a["seed"])

    # seuil regle sur la validation (jamais sur le test)
    val_probs, val_labels = predict(model, val_loader, device)
    thr_tuned = choose_threshold(val_probs, val_labels, args.target_sens)
    print(f"[eval] seuil regle sur val pour sensibilite >= {args.target_sens:.0%} : {thr_tuned:.3f}")

    # test
    probs, labels = predict(model, test_loader, device)
    setting = "test" if args.test_pos_ratio is None else f"test_pos{args.test_pos_ratio}"
    np.savez(out / "predictions" / f"{args.run}_{setting}.npz", probs=probs, labels=labels,
             thr_default=0.5, thr_tuned=thr_tuned)

    result = {"run": args.run, "model": a["model"], "regime": a["regime"], "image_size": size,
              "setting": setting, "n_test": int(len(labels)),
              "pos_rate_test": float(labels.mean()), "thr_tuned": thr_tuned,
              "test": full_report(probs, labels, 0.5, thr_tuned)}
    result["test"]["ci95_at_tuned_threshold"] = bootstrap_ci(probs, labels, thr_tuned, args.n_boot)

    # complexite
    if not args.skip_complexity:
        result["complexity"] = complexity(model, size, device)
        c = result["complexity"]
        print(f"[complexite] {c['n_params']/1e6:.2f} M params | {c['gflops']:.3f} GFLOPs | "
              f"CPU {c['latency_ms_cpu']:.1f} ms")

    suffix = "" if args.test_pos_ratio is None else f"_{setting}"
    with open(out / "metrics" / f"{args.run}_eval{suffix}.json", "w") as f:
        json.dump(result, f, indent=2)

    t = result["test"]
    s = t["at_tuned_threshold"]
    print(f"[test] AUC-PR {t['auc_pr']:.4f} | AUC-ROC {t['auc_roc']:.4f} | ECE {t['calibration']['ece']:.4f} | "
          f"sens {s['sensitivity']:.3f} | spec {s['specificity']:.3f} | MCC {s['mcc']:.3f}")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluation d'un modele entraine")
    p.add_argument("--run", required=True, help="nom du run (checkpoint dans outputs/checkpoints/)")
    p.add_argument("--splits_dir", default="data/splits")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--target_sens", type=float, default=0.95)
    p.add_argument("--test_pos_ratio", type=float, default=None,
                   help="simule un desequilibre sur le test (ex. 0.05)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--skip_complexity", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    evaluate_run(parse_args())