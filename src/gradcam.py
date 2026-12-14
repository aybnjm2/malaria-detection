"""
gradcam.py : galeries Grad-CAM++ (TP / FN / FP / TN) pour un run entraine ET evalue

  python src/gradcam.py --run custom_scratch_seed0

Sortie : outputs/figures/gradcam_{run}_{TP|FN|FP|TN}.png
Les FP / FN affiches sont les erreurs les plus confiantes (analyse d'erreurs).
Necessite les predictions de evaluate.py (outputs/predictions/{run}_test.npz).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

from data import IMAGENET_MEAN, IMAGENET_STD, MalariaDataset, get_transforms
from evaluate import load_model


def get_target_layer(model, arch):
    """Derniere couche convolutive de chaque architecture."""
    return {"custom": lambda: model.block4,
            "densenet121": lambda: model.features[-1],
            "efficientnet_b0": lambda: model.bn2}[arch]()


def compute_cam(model, x, layer):
    """x : (B,3,H,W) normalise, sur le device du modele. Retourne (B,H,W) dans [0,1] :
    evidence pour la classe 'infectee'."""
    targets = [BinaryClassifierOutputTarget(1)] * x.shape[0]
    with GradCAMPlusPlus(model=model, target_layers=[layer]) as cam:
        return cam(input_tensor=x, targets=targets)


def denormalize(x):
    """Tenseur normalise (3,H,W) -> image RGB float [0,1] (H,W,3)."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def select_samples(probs, labels, thr, n, seed=0):
    pred = probs >= thr
    cats = {"TP": pred & (labels == 1), "FN": ~pred & (labels == 1),
            "FP": pred & (labels == 0), "TN": ~pred & (labels == 0)}
    rng = np.random.default_rng(seed)
    selected = {}
    for name, mask in cats.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            selected[name] = []
        elif name == "FP":      # fausses alertes les plus confiantes
            selected[name] = idx[np.argsort(-probs[idx])][:n].tolist()
        elif name == "FN":      # infectees ratees avec la proba la plus basse
            selected[name] = idx[np.argsort(probs[idx])][:n].tolist()
        else:                   # TP / TN : tirage aleatoire
            selected[name] = rng.choice(idx, size=min(n, len(idx)), replace=False).tolist()
    return selected


def make_gallery(model, layer, dataset, probs, indices, category, run, out_dir, device):
    if not indices:
        print(f"[gallery] {category}: aucun exemple")
        return
    x = torch.stack([dataset[i][0] for i in indices]).to(device)
    cams = compute_cam(model, x, layer)

    fig, axes = plt.subplots(2, len(indices), figsize=(2.2 * len(indices), 4.8), squeeze=False)
    for j, i in enumerate(indices):
        rgb = denormalize(x[j])
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(f"#{i}  p={probs[i]:.2f}", fontsize=8)
        axes[1, j].imshow(show_cam_on_image(rgb, cams[j], use_rgb=True))
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle(f"{run} | {category} | Grad-CAM++", fontsize=10)
    fig.tight_layout()
    path = Path(out_dir) / "figures" / f"gradcam_{run}_{category}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[gallery] {category}: {path}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    model, a = load_model(out / "checkpoints" / f"{args.run}.pt", device)
    layer = get_target_layer(model, a["model"])

    pred = np.load(out / "predictions" / f"{args.run}_test.npz")
    probs, labels, thr = pred["probs"], pred["labels"].astype(int), float(pred["thr_tuned"])

    df = pd.read_csv(Path(args.splits_dir) / "test.csv")
    if len(df) != len(probs):
        raise ValueError("test.csv ne correspond pas aux predictions : "
                         "evaluer sans --test_pos_ratio pour utiliser gradcam.py")
    dataset = MalariaDataset(df, get_transforms(a["image_size"], train=False))

    for category, indices in select_samples(probs, labels, thr, args.n, args.seed).items():
        make_gallery(model, layer, dataset, probs, indices, category, args.run, out, device)


def parse_args():
    p = argparse.ArgumentParser(description="Galeries Grad-CAM++")
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=6, help="images par categorie (TP/FN/FP/TN)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits_dir", default="data/splits")
    p.add_argument("--out_dir", default="outputs")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())