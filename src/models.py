"""models.py : DenseNet121 / EfficientNet-B0 pre-entraines (timm), sortie = 1 logit"""

import timm


def build_pretrained(name, freeze_backbone=False, pretrained=True, drop_rate=0.2):
    """name : 'densenet121' ou 'efficientnet_b0'.
    freeze_backbone=True  -> seule la tete (classifier) est entrainee.
    freeze_backbone=False -> fine-tuning complet."""
    model = timm.create_model(name, pretrained=pretrained, num_classes=1, drop_rate=drop_rate)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def set_train_mode(model, freeze_backbone):
    """A la place de model.train(). Si le backbone est gele, il reste en eval()
    pour que les statistiques des BatchNorm ne soient pas mises a jour."""
    model.train()
    if freeze_backbone:
        for m in model.modules():
            m.eval()
        model.get_classifier().train()


def get_param_groups(model, lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4):
    """Groupes de parametres pour AdamW : lr different backbone / tete (parametres geles ignores)."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return [{"params": ps, "lr": lr, "weight_decay": weight_decay}
            for ps, lr in ((backbone, lr_backbone), (head, lr_head)) if ps]