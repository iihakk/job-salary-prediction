"""Models written by hand so that they follow the lectures exactly (scikit-learn has no version of them).

SigmoidMLP        Lec 6-7: sigmoid hidden units, squared error, backpropagation, stochastic or batch updates
MultiwayTree      Lec 9-10: ID3 (information gain) and C4.5 (gain ratio) on the categories themselves,
                  with reduced-error pruning on a held-out part of the training data
BayesNetClassifier  Lec 11: a Bayesian network with a given structure; CPTs learned by counting
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class SigmoidMLP:
    """Feed-forward network with sigmoid hidden layers.

    regression: one identity output unit (predicts the standardised log salary), squared error
    classification: one sigmoid output per class with 0/1 targets, squared error, predict the largest output
    mode "sgd": weights are updated after every sample (stochastic); "batch": once per pass over the data
    """

    def __init__(self, task="classification", hidden=(32,), lr=0.05, epochs=20, mode="sgd", seed=42, n_classes=4):
        self.task, self.hidden, self.lr, self.epochs, self.mode = task, tuple(hidden), lr, epochs, mode
        self.seed, self.n_classes = seed, n_classes

    def _forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            last = i == len(self.W) - 1
            acts.append(z if (last and self.task == "regression") else sigmoid(z))
        return acts

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        if self.task == "regression":
            self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y))
            T = ((np.asarray(y) - self.y_mean) / self.y_std).reshape(-1, 1)
        else:
            T = np.eye(self.n_classes)[np.asarray(y, dtype=int)]
        sizes = [X.shape[1], *self.hidden, T.shape[1]]
        #small random starting weights, scaled by the number of inputs of each unit
        self.W = [rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.loss_curve_ = []
        n = len(X)
        for _ in range(self.epochs):
            if self.mode == "sgd":
                for i in rng.permutation(n):
                    self._update(X[i:i + 1], T[i:i + 1], 1.0)
            else:
                self._update(X, T, 1.0 / n)
            out = self._forward(X)[-1]
            self.loss_curve_.append(float(0.5 * np.mean(np.sum((T - out) ** 2, axis=1))))
            #optional hook, used by a07 to score the test set after every pass
            if getattr(self, "on_pass", None):
                self.on_pass(self)
        return self

    def _update(self, X, T, scale):
        acts = self._forward(X)
        out = acts[-1]
        #output delta: (target - output), times o(1 - o) for a sigmoid output unit
        delta = (T - out) if self.task == "regression" else (T - out) * out * (1 - out)
        for layer in range(len(self.W) - 1, -1, -1):
            a_in = acts[layer]
            grad_W, grad_b = a_in.T @ delta, delta.sum(axis=0)
            if layer > 0:
                #hidden delta: h(1 - h) times the weighted sum of the deltas above
                delta = (delta @ self.W[layer].T) * a_in * (1 - a_in)
            self.W[layer] += self.lr * scale * grad_W
            self.b[layer] += self.lr * scale * grad_b

    def _out(self, X):
        out, step = [], 20000
        for s in range(0, len(X), step):
            out.append(self._forward(np.asarray(X[s:s + step], dtype=np.float64))[-1])
        return np.vstack(out)

    def predict(self, X):
        out = self._out(X)
        if self.task == "regression":
            return out[:, 0] * self.y_std + self.y_mean
        return np.argmax(out, axis=1)

    def predict_proba(self, X):
        if self.task == "regression":
            raise AttributeError("regression network")
        out = self._out(X)
        return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


def _entropy(counts):
    counts = counts[counts > 0]
    if counts.sum() == 0:
        return 0.0
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


class MultiwayTree:
    """ID3 (criterion="gain") or C4.5 (criterion="gain_ratio") on integer-coded categorical features.

    One branch per value of the chosen feature; a feature is used at most once on a path.
    prune=True: grow on 80% of the training data, then reduced-error pruning on the other 20% (Lec 10):
    going bottom-up, a node becomes a leaf (its majority class) if validation accuracy does not drop.
    """

    def __init__(self, criterion="gain", min_samples_split=2, max_depth=None, prune=False, n_classes=4, seed=42):
        self.criterion, self.min_samples_split, self.max_depth = criterion, min_samples_split, max_depth
        self.prune, self.n_classes, self.seed = prune, n_classes, seed

    def _build(self, X, y, idx, feats, depth):
        counts = np.bincount(y[idx], minlength=self.n_classes)
        node = {"counts": counts, "feature": None, "children": {}}
        if (counts.max() == len(idx) or len(idx) < self.min_samples_split or not feats
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        h, n = _entropy(counts), len(idx)
        best, best_f = 1e-12, None
        for f in feats:
            v = X[idx, f]
            nv = int(v.max()) + 1
            table = np.bincount(v * self.n_classes + y[idx], minlength=nv * self.n_classes).reshape(nv, self.n_classes)
            sizes = table.sum(axis=1)
            sizes_nz = sizes[sizes > 0]
            if len(sizes_nz) < 2:
                continue
            gain = h - sum(s / n * _entropy(row) for s, row in zip(sizes, table) if s > 0)
            if self.criterion == "gain_ratio":
                split_info = float(-(sizes_nz / n * np.log2(sizes_nz / n)).sum())
                gain = gain / split_info
            if gain > best:
                best, best_f = gain, f
        if best_f is None:
            return node
        node["feature"] = best_f
        rest = [f for f in feats if f != best_f]
        v = X[idx, best_f]
        for val in np.unique(v):
            node["children"][int(val)] = self._build(X, y, idx[v == val], rest, depth + 1)
        return node

    def _reduced_error_prune(self, node, X, y, idx):
        majority = int(np.argmax(node["counts"]))
        leaf_correct = int(np.sum(y[idx] == majority))
        if node["feature"] is None:
            return leaf_correct
        v = X[idx, node["feature"]]
        sub_correct = 0
        seen = np.zeros(len(idx), dtype=bool)
        for val, child in node["children"].items():
            m = v == val
            seen |= m
            sub_correct += self._reduced_error_prune(child, X, y, idx[m])
        sub_correct += int(np.sum(y[idx[~seen]] == majority))        #values never seen here go to the majority
        if leaf_correct >= sub_correct:
            node["feature"], node["children"] = None, {}
            return leaf_correct
        return sub_correct

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.int64), np.asarray(y, dtype=np.int64)
        idx = np.arange(len(y))
        if self.prune:
            rng = np.random.default_rng(self.seed)
            val_mask = np.zeros(len(y), dtype=bool)
            for c in range(self.n_classes):
                members = np.where(y == c)[0]
                val_mask[rng.choice(members, int(round(0.2 * len(members))), replace=False)] = True
            grow, val = idx[~val_mask], idx[val_mask]
        else:
            grow, val = idx, None
        self.tree_ = self._build(X, y, grow, list(range(X.shape[1])), 0)
        if self.prune:
            self._reduced_error_prune(self.tree_, X, y, val)
        return self

    def _leaf(self, x):
        node = self.tree_
        while node["feature"] is not None:
            child = node["children"].get(int(x[node["feature"]]))
            if child is None:
                break
            node = child
        return node["counts"]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.int64)
        c = np.array([self._leaf(x) for x in X], dtype=float)
        return c / c.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def n_leaves(self):
        def count(node):
            return 1 if node["feature"] is None else sum(count(ch) for ch in node["children"].values())
        return count(self.tree_)


class BayesNetClassifier:
    """Bayesian network over the class C and the 7 categorical features (Lec 11).

    parents: {node: [parent nodes]}, nodes are "C" or a feature index 0..6.
    Every CPT is learned by counting, with alpha added to every count (alpha = 0 is the plain count ratio).
    Prediction: for each class c, multiply the CPT entries that involve C and keep the largest product.
    """

    def __init__(self, parents=None, alpha=1.0, n_classes=4, cards=None):
        self.parents, self.alpha, self.n_classes, self.cards = parents, alpha, n_classes, cards

    def _card(self, node):
        return self.n_classes if node == "C" else self.cards[node]

    def _parent_index(self, cols, pa):
        index = np.zeros(len(next(iter(cols.values()))), dtype=np.int64)
        for p in pa:
            index = index * self._card(p) + cols[p]
        return index

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.int64)
        cols = {j: X[:, j] for j in range(X.shape[1])}
        cols["C"] = np.asarray(y, dtype=np.int64)
        self.cpt_ = {}
        for node, pa in self.parents.items():
            n_pa = int(np.prod([self._card(p) for p in pa])) if pa else 1
            k = self._card(node)
            counts = np.zeros((n_pa, k))
            np.add.at(counts, (self._parent_index(cols, pa), cols[node]), 1)
            self.cpt_[node] = np.log((counts + self.alpha) / (counts.sum(axis=1, keepdims=True) + self.alpha * k + 1e-300))
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.int64)
        cols = {j: X[:, j] for j in range(X.shape[1])}
        logp = np.zeros((len(X), self.n_classes))
        for c in range(self.n_classes):
            cols["C"] = np.full(len(X), c)
            for node, pa in self.parents.items():
                if node == "C" or "C" in pa:
                    logp[:, c] += self.cpt_[node][self._parent_index(cols, pa), cols[node]]
        logp -= logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def n_parameters(self):
        return int(sum((self._card(node) - 1) * (cpt.shape[0]) for node, cpt in self.cpt_.items()))
