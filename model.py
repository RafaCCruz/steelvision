import torch
import torch.nn as nn
import torch.nn.functional as F
from synth import CLASSES


class DefectNet(nn.Module):
    """CNN pequena com Global Average Pooling, o que permite gerar mapas CAM
    (mostram ONDE na chapa o modelo enxergou o defeito)."""

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.b1, self.b2, self.b3 = blk(1, 16), blk(16, 32), blk(32, 64)
        self.fc = nn.Linear(64, n_classes)

    def features(self, x):
        x = F.max_pool2d(self.b1(x), 2)
        x = F.max_pool2d(self.b2(x), 2)
        return self.b3(x)

    def forward(self, x):
        return self.fc(self.features(x).mean((2, 3)))

    @torch.no_grad()
    def cam(self, x, cls):
        f = self.features(x)[0]                       # (64, h, w)
        m = torch.einsum("c,chw->hw", self.fc.weight[cls], f)
        m = F.interpolate(m[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        return m.numpy()
