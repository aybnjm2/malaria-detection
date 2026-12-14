import argparse
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 1 = infectee (classe positive) 0 = saine
CLASSES = {"Uninfected": 0, "Parasitized": 1}


def _patient_id(filename):
    """'C100P61ThinF_IMG_20150918_144104_cell_162.png' -> 'C100P61ThinF'"""
    return filename.split("_IMG")[0] if "_IMG" in filename else filename


def build_splits(root, out_dir, seed=42, val_size=0.15, test_size=0.15):
    """Cree train.csv / val.csv / test.csv sans fuite entre patients."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [{"path": str(p), "label": label, "patient": _patient_id(p.name)}
            for cls, label in CLASSES.items() for p in sorted((root / cls).glob("*.png"))]
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"Aucune image .png trouvee dans {root}")

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=df["patient"]))
    trainval, test = df.iloc[trainval_idx], df.iloc[test_idx]

    gss = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    train_idx, val_idx = next(gss.split(trainval, groups=trainval["patient"]))
    train, val = trainval.iloc[train_idx], trainval.iloc[val_idx]

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name:5s}: {len(part):6d} images | {part['patient'].nunique():4d} patients | "
              f"% infectees = {100 * part['label'].mean():.1f}")


def subsample_positives(df, pos_ratio=0.05, seed=42):
    """Simule un desequilibre : garde seulement pos_ratio d'infectees."""
    neg, pos = df[df["label"] == 0], df[df["label"] == 1]
    n_pos = int(len(neg) * pos_ratio / (1 - pos_ratio))
    pos = pos.sample(n=min(n_pos, len(pos)), random_state=seed)
    return pd.concat([neg, pos]).sample(frac=1, random_state=seed).reset_index(drop=True)


def get_transforms(image_size=224, train=True):
    """Augmentations (train) ou simple redimensionnement (val/test), puis normalisation ImageNet."""
    if train:
        aug = [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=180, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03, p=0.7),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ]
    else:
        aug = [A.Resize(image_size, image_size)]
    return A.Compose(aug + [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class MalariaDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.transform(image=np.array(Image.open(row["path"]).convert("RGB")))["image"]
        return img, torch.tensor(row["label"], dtype=torch.float32)


def get_dataloaders(splits_dir, image_size=224, batch_size=64, num_workers=4,
                    train_pos_ratio=None, test_pos_ratio=None, seed=42):
    """Retourne (train_loader, val_loader, test_loader).
    train_pos_ratio / test_pos_ratio (ex. 0.05) : simulent un desequilibre de classes."""
    splits_dir = Path(splits_dir)
    train_df, val_df, test_df = (pd.read_csv(splits_dir / f"{s}.csv") for s in ("train", "val", "test"))

    if train_pos_ratio is not None:
        train_df = subsample_positives(train_df, train_pos_ratio, seed)
    if test_pos_ratio is not None:
        test_df = subsample_positives(test_df, test_pos_ratio, seed)

    def loader(df, train):
        ds = MalariaDataset(df, get_transforms(image_size, train=train))
        return DataLoader(ds, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                          shuffle=train, drop_last=train)

    return loader(train_df, True), loader(val_df, False), loader(test_df, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Creation des splits train/val/test")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--out", default="data/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_splits(args.root, args.out, seed=args.seed)