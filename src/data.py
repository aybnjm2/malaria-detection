import argparse
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 1 = infectee (classe positive) / 0 = saine
CLASSES = {"Uninfected": 0, "Parasitized": 1}

# Splits
def _patient_id(filename: str) -> str:
    """Extrait l'identifiant patient du nom de fichier.
    Ex : 'C100P61ThinF_IMG_20150918_144104_cell_162.png' -> 'C100P61ThinF'
    Si le motif n'est pas trouve, on utilise le nom complet (pas de groupe).
    """
    return filename.split("_IMG")[0] if "_IMG" in filename else filename


def build_splits(root, out_dir, seed=42, val_size=0.15, test_size=0.15):
    """Cree train.csv / val.csv / test.csv, sans fuite entre patients."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls_name, label in CLASSES.items():
        for p in sorted((root / cls_name).glob("*.png")):
            rows.append({"path": str(p), "label": label, "patient": _patient_id(p.name)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"Aucune image .png trouvee dans {root}")

    # 1er decoupage : test
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["patient"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    # 2eme decoupage : val (proportion recalculee sur le reste)
    rel_val = val_size / (1 - test_size)
    gss = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    train_idx, val_idx = next(gss.split(trainval, groups=trainval["patient"]))
    train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):6d} images | "
              f"{part['patient'].nunique():4d} patients | "
              f"% infectees = {100 * part['label'].mean():.1f}")


def subsample_positives(df, pos_ratio=0.05, seed=42):
    """Sous-echantillonne les infectees pour simuler un desequilibre realiste
    (parasitemie faible). Utile surtout pour le jeu de test."""
    neg = df[df["label"] == 0]
    pos = df[df["label"] == 1]
    n_pos = int(len(neg) * pos_ratio / (1 - pos_ratio))
    pos = pos.sample(n=min(n_pos, len(pos)), random_state=seed)
    return pd.concat([neg, pos]).sample(frac=1, random_state=seed).reset_index(drop=True)


# Transformations
def get_transforms(image_size=224, train=True, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Augmentations (train) ou simple redimensionnement (val/test)."""
    if train:
        aug = [
            A.Resize(image_size, image_size),
            # une cellule n'a pas d'orientation tout est valide
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=180, p=0.5),
            # variabilite de coloration / acquisition
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.7),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ]
    else:
        aug = [A.Resize(image_size, image_size)]
    aug += [A.Normalize(mean=mean, std=std), ToTensorV2()]
    return A.Compose(aug)


# Dataset
class MalariaDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = np.array(Image.open(row["path"]).convert("RGB"))
        if self.transform:
            img = self.transform(image=img)["image"]
        label = torch.tensor(row["label"], dtype=torch.float32)
        return img, label


# DataLoaders
def get_dataloaders(splits_dir, image_size=224, batch_size=64, num_workers=4,
                    use_weighted_sampler=False, train_pos_ratio=None,
                    test_pos_ratio=None, seed=42):
    """Retourne (train_loader, val_loader, test_loader).

    train_pos_ratio / test_pos_ratio : si renseigne (ex. 0.05), simule un
    desequilibre en sous-echantillonnant les infectees.
    use_weighted_sampler : reequilibre les batchs d'entrainement.
    """
    splits_dir = Path(splits_dir)
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    if train_pos_ratio is not None:
        train_df = subsample_positives(train_df, train_pos_ratio, seed)
    if test_pos_ratio is not None:
        test_df = subsample_positives(test_df, test_pos_ratio, seed)

    train_ds = MalariaDataset(train_df, get_transforms(image_size, train=True))
    val_ds = MalariaDataset(val_df, get_transforms(image_size, train=False))
    test_ds = MalariaDataset(test_df, get_transforms(image_size, train=False))

    sampler = None
    if use_weighted_sampler:
        counts = train_df["label"].value_counts()
        weights = train_df["label"].map(lambda y: 1.0 / counts[y]).values
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=(sampler is None), sampler=sampler,
                              drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def compute_pos_weight(train_df):
    """pos_weight = n_negatifs / n_positifs, a passer a BCEWithLogitsLoss."""
    n_pos = int((train_df["label"] == 1).sum())
    n_neg = int((train_df["label"] == 0).sum())
    return torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Creation des splits train/val/test")
    parser.add_argument("--root", default="data/raw/cell_images")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_splits(args.root, args.out, seed=args.seed)