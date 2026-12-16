"""Treina o classificador e salva modelo + métricas em artifacts/."""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from synth import CLASSES, dataset
from model import DefectNet

torch.manual_seed(0)
os.makedirs("artifacts", exist_ok=True)
Xtr, ytr = dataset(700, seed=1)
Xva, yva = dataset(150, seed=2)
Xte, yte = dataset(200, seed=3)
t = lambda a: torch.tensor(a)
Xtr, Xva, Xte = t(Xtr), t(Xva), t(Xte)
ytr, yva, yte = t(ytr).long(), t(yva).long(), t(yte).long()

net = DefectNet()
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
EPOCHS = 12
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * (len(Xtr) // 64 + 1))


def acc(X, y):
    net.eval()
    with torch.no_grad():
        return (net(X).argmax(1) == y).float().mean().item()


for ep in range(EPOCHS):
    net.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]
        xb = Xtr[idx]
        if np.random.rand() < .5:
            xb = xb.flip(-1)
        loss = nn.functional.cross_entropy(net(xb), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoca {ep+1}/{EPOCHS} val_acc={acc(Xva, yva):.3f}", flush=True)

net.eval()
with torch.no_grad():
    pred = net(Xte).argmax(1).numpy()
cm = np.zeros((len(CLASSES),) * 2, int)
for a, b in zip(yte.numpy(), pred):
    cm[a, b] += 1
metrics = {"acc_teste": float((pred == yte.numpy()).mean()), "classes": CLASSES,
           "matriz_confusao": cm.tolist(),
           "recall": (cm.diagonal() / cm.sum(1)).round(4).tolist(),
           "precisao": (cm.diagonal() / np.maximum(cm.sum(0), 1)).round(4).tolist()}
json.dump(metrics, open("artifacts/metrics.json", "w"), indent=1)
torch.save(net.state_dict(), "artifacts/model.pt")
print("acuracia no teste:", round(metrics["acc_teste"], 4))
