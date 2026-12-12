import timm
import torch.nn as nn

SUPPORTED = ("densenet121", "efficientnet_b0")


# Construction
def build_pretrained(name, freeze_backbone=False, pretrained=True, drop_rate=0.2):
    """name : 'densenet121' ou 'efficientnet_b0'.

    freeze_backbone=True  -> regime (a) : seule la tete (classifier) est entrainee.
    freeze_backbone=False -> regime (b) : fine-tuning complet.
    """
    if name not in SUPPORTED:
        raise ValueError(f"Modele inconnu '{name}'. Choix : {SUPPORTED}")

    model = timm.create_model(
        name,
        pretrained=pretrained,
        num_classes=1,        # 1 logit : infectee vs saine
        drop_rate=drop_rate,  # dropout avant la tete
    )

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        # on re-active uniquement la tete (nommee 'classifier' pour les 2 modeles)
        for p in model.get_classifier().parameters():
            p.requires_grad = True

    return model


# Mode train / eval
def set_train_mode(model, freeze_backbone):
    """A appeler au debut de chaque epoch a la place de model.train().

    Si le backbone est gele, on le met en eval() pour que les statistiques des
    BatchNorm (moyenne/variance) ne soient PAS mises a jour. Seule la tete
    reste en mode train (dropout actif).
    """
    model.train()
    if freeze_backbone:
        for m in model.modules():
            m.eval()
        model.get_classifier().train()


# Param groups (learning rates differencies)
def get_param_groups(model, lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4):
    """Retourne les groupes de parametres pour AdamW.

    Exemple :
        optimizer = torch.optim.AdamW(get_param_groups(model, 1e-4, 1e-3))
    Les parametres geles (requires_grad=False) sont ignores.
    """
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head, backbone = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (head if id(p) in head_ids else backbone).append(p)

    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay})
    if head:
        groups.append({"params": head, "lr": lr_head, "weight_decay": weight_decay})
    return groups


# Degel
def unfreeze_all(model):
    """Reactive tous les parametres (passage au fine-tuning complet)."""
    for p in model.parameters():
        p.requires_grad = True


# Utilitaires
def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters()
               if (p.requires_grad or not trainable_only))


if __name__ == "__main__":
    # petit test rapide (sans telecharger les poids)
    import torch
    for n in SUPPORTED:
        m = build_pretrained(n, freeze_backbone=True, pretrained=False)
        out = m(torch.randn(2, 3, 224, 224))
        print(f"{n:16s} sortie={tuple(out.shape)} | "
              f"total={count_params(m)/1e6:.2f} M | "
              f"entrainables={count_params(m, trainable_only=True)/1e6:.4f} M")