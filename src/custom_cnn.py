"""
custom_cnn.py : CNN personnalise (volet 2), entree 96x96, sortie = 1 logit

  Stem Conv3x3(32) -> Bloc1 2xConv3x3(32) + MaxPool (48x48)
  -> Bloc2 ResSep(64) + MaxPool (24x24) -> Bloc3 ResSep(128)+SE + MaxPool (12x12)
  -> Bloc4 ResSep(256)+SE -> Global Average Pooling -> Dropout -> Linear(1)
"""

import torch.nn as nn


def conv_bn_relu(in_ch, out_ch, k=3):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class SeparableConv(nn.Module):
    """Depthwise 3x3 (par canal) + pointwise 1x1 (melange des canaux)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.pointwise(self.depthwise(x)))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation : apprend un poids par canal."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True),
                                nn.Linear(hidden, channels), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class ResSepBlock(nn.Module):
    """2 convs separables + connexion residuelle + SE (optionnel)."""

    def __init__(self, in_ch, out_ch, use_se=True):
        super().__init__()
        self.conv1 = SeparableConv(in_ch, out_ch)
        self.conv2 = SeparableConv(out_ch, out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.shortcut = (nn.Identity() if in_ch == out_ch else
                         nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                       nn.BatchNorm2d(out_ch)))

    def forward(self, x):
        out = self.se(self.conv2(self.relu(self.conv1(x))))
        return self.relu(out + self.shortcut(x))


class CustomCNN(nn.Module):
    def __init__(self, use_se=True, dropout=0.4):
        super().__init__()
        self.stem = conv_bn_relu(3, 32)
        self.block1 = nn.Sequential(conv_bn_relu(32, 32), conv_bn_relu(32, 32), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(ResSepBlock(32, 64, use_se=False), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(ResSepBlock(64, 128, use_se=use_se), nn.MaxPool2d(2))
        self.block4 = ResSepBlock(128, 256, use_se=use_se)   # cible de Grad-CAM
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, 1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(self.stem(x)))))
        return self.classifier(self.dropout(self.pool(x).flatten(1)))