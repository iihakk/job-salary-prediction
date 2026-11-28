"""Feed-forward network for salary regression (PyTorch). Same file as in Phase IV, plus an optional per-epoch
callback in fit() that the model service uses to report training progress.

Everything the experiments vary is an argument: hidden layer sizes, activation, loss function, target (log salary or
dollars), optimiser, learning rate, weight decay, dropout, batch size. Training uses mini-batches and stops early when
the loss on a held-out 10% of the training rows has not improved for `patience` passes; the best weights are kept.
The target is standardised inside fit(), and predict() always returns log salary so every setting is scored the same way.
"""
import copy

import numpy as np
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "identity": nn.Identity}
MIN_SALARY = 10_000.0          #only used to clip a dollar-trained network before taking the log


class SalaryNet:
    def __init__(self, hidden=(256, 128), activation="relu", loss="mse", target="log", optimizer="adam", lr=1e-3,
                 weight_decay=1e-4, dropout=0.0, batch_size=256, max_epochs=200, patience=10, val_fraction=0.1,
                 quantiles=(), huber_delta=1.0, seed=0):
        self.hidden, self.activation, self.loss, self.target = tuple(hidden), activation, loss, target
        self.optimizer, self.lr, self.weight_decay, self.dropout = optimizer, lr, weight_decay, dropout
        self.batch_size, self.max_epochs, self.patience, self.val_fraction = batch_size, max_epochs, patience, val_fraction
        self.quantiles, self.huber_delta, self.seed = tuple(quantiles), huber_delta, seed

    # ---------------- model and loss ----------------
    def _build(self, n_in):
        layers, d = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(d, h), ACTIVATIONS[self.activation]()]
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            d = h
        #output 0 is the salary estimate; one extra output per requested quantile
        layers.append(nn.Linear(d, 1 + len(self.quantiles)))
        return nn.Sequential(*layers)

    def _loss(self, out, y, w):
        e = y - out[:, 0]
        if self.loss == "mse":
            per_row = e ** 2
        elif self.loss == "mae":
            per_row = e.abs()
        elif self.loss == "huber":
            a, d = e.abs(), self.huber_delta
            per_row = torch.where(a <= d, 0.5 * e ** 2, d * (a - 0.5 * d))
        else:
            raise ValueError(self.loss)
        total = (w * per_row).sum() / w.sum()
        for k, q in enumerate(self.quantiles):
            #pinball loss: under-predictions cost q, over-predictions cost 1 - q
            eq = y - out[:, k + 1]
            total = total + (w * torch.maximum(q * eq, (q - 1) * eq)).sum() / w.sum()
        return total

    # ---------------- training ----------------
    def fit(self, X, y_log, sample_weight=None, on_epoch=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y_log = np.asarray(y_log, dtype=np.float64)
        t = y_log if self.target == "log" else np.exp(y_log)
        self.t_mean_, self.t_std_ = float(t.mean()), float(t.std())
        z = ((t - self.t_mean_) / self.t_std_).astype(np.float32)
        w = np.ones(len(z), dtype=np.float32) if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)

        idx = rng.permutation(len(z))
        n_val = int(round(self.val_fraction * len(z)))
        va, tr = idx[:n_val], idx[n_val:]
        self.val_idx_ = va                     #rows the network never trains on (used for early stopping)
        Xtr, ztr, wtr = torch.from_numpy(X[tr]), torch.from_numpy(z[tr]), torch.from_numpy(w[tr])
        Xva, zva, wva = torch.from_numpy(X[va]), torch.from_numpy(z[va]), torch.from_numpy(w[va])

        net = self._build(X.shape[1])
        if self.optimizer == "adam":
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        elif self.optimizer == "sgd_momentum":
            opt = torch.optim.SGD(net.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        elif self.optimizer == "sgd":
            opt = torch.optim.SGD(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        else:
            raise ValueError(self.optimizer)

        best, best_state, wait, self.val_curve_ = np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                self._loss(net(Xtr[b]), ztr[b], wtr[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float(self._loss(net(Xva), zva, wva))
            self.val_curve_.append(val)
            if on_epoch is not None:
                on_epoch(epoch + 1, val)
            if not np.isfinite(val):
                break
            if val < best - 1e-5:
                best, best_state, wait = val, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net_, self.epochs_ = net, epoch + 1
        self.n_params_ = int(sum(p.numel() for p in net.parameters()))
        return self

    # ---------------- prediction ----------------
    def _raw(self, X):
        with torch.no_grad():
            out = self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy().astype(np.float64)
        return out * self.t_std_ + self.t_mean_

    def predict(self, X):
        """Predicted log salary."""
        p = self._raw(X)[:, 0]
        return p if self.target == "log" else np.log(np.clip(p, MIN_SALARY, None))

    def predict_quantiles(self, X):
        """Predicted log-salary quantiles, one column per requested quantile."""
        q = self._raw(X)[:, 1:]
        return q if self.target == "log" else np.log(np.clip(q, MIN_SALARY, None))


class SeedEnsemble:
    """The same network trained from several random starts; the prediction is the average."""

    def __init__(self, seeds=(0, 1, 2, 3, 4), **net_args):
        self.seeds, self.net_args = tuple(seeds), net_args

    def fit(self, X, y_log, sample_weight=None):
        self.nets_ = [SalaryNet(**self.net_args, seed=s).fit(X, y_log, sample_weight) for s in self.seeds]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.nets_], axis=0)

    def predict_quantiles(self, X):
        return np.mean([m.predict_quantiles(X) for m in self.nets_], axis=0)
