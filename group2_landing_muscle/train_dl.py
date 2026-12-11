"""Deep-learning surrogate: joint-angle curves -> muscle-force curves (same folds/metrics as train_baselines.py).

    python train_dl.py cnn angles          # E1 with the 1D-CNN
    python train_dl.py gru angles+grf      # E2 with the bidirectional GRU
    python train_dl.py all all             # both models x the given features

Inside each training fold 15% of the SUBJECTS are held out for early stopping (no test data touches training).
Targets are z-scored per muscle on the training fold; loss = MSE. CPU is enough (~500 samples x 64 steps).
"""
import os
import sys

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from train_baselines import FEATURES, SEED, evaluate, standardize

EPOCHS, PATIENCE, BATCH, LR = 300, 30, 32, 1e-3
torch.set_num_threads(os.cpu_count())


class CNN(nn.Module):
    """Same-length 1D convolutions; dilations widen the receptive field to ~the whole 64-step phase."""

    def __init__(self, n_in, n_out, h=64):
        super().__init__()
        layers, c = [], n_in
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(c, h, 5, padding=2 * d, dilation=d), nn.GELU(), nn.Dropout(0.1)]
            c = h
        self.body, self.head = nn.Sequential(*layers), nn.Conv1d(h, n_out, 1)

    def forward(self, x):  # (B, T, F) -> (B, T, M)
        return self.head(self.body(x.transpose(1, 2))).transpose(1, 2)


class GRU(nn.Module):
    """Bidirectional: the whole landing is recorded before predicting (offline surrogate)."""

    def __init__(self, n_in, n_out, h=64):
        super().__init__()
        self.rnn = nn.GRU(n_in, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(2 * h, n_out)

    def forward(self, x):
        return self.head(self.rnn(x)[0])


def make_fit_predict(arch):
    def fit_predict(Xtr, Ytr, mtr, Xte):
        torch.manual_seed(SEED)
        Xtr, Xte, _ = standardize(Xtr, Xte)
        Ytr_z, (ym, ys) = standardize(Ytr)
        fit, val = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED).split(Xtr, groups=mtr["sub"]))
        t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        xf, yf, xv, yv = t(Xtr[fit]), t(Ytr_z[fit]), t(Xtr[val]), t(Ytr_z[val])
        net = {"cnn": CNN, "gru": GRU}[arch](Xtr.shape[2], Ytr.shape[2])
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        best, best_state, wait = np.inf, None, 0
        for _ in range(EPOCHS):
            net.train()
            for i in torch.randperm(len(xf)).split(BATCH):
                opt.zero_grad()
                nn.functional.mse_loss(net(xf[i]), yf[i]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(net(xv), yv).item()
            if v < best:
                best, best_state, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            return net(t(Xte)).numpy() * ys + ym
    return fit_predict


if __name__ == "__main__":
    arch = sys.argv[1] if len(sys.argv) > 1 else "cnn"
    feats = sys.argv[2] if len(sys.argv) > 2 else "angles"
    for a in (("cnn", "gru") if arch == "all" else (arch,)):
        for f in (FEATURES if feats == "all" else (feats,)):
            evaluate(a, f, make_fit_predict(a))
