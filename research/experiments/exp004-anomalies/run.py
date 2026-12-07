"""EXP-004 — synthetic anomaly detection with Code 8 dynamics features.

Preregistered protocol: see PROTOCOL.md. Results: RESULTS.md.

Usage:
    python run.py

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import numpy as np

from code8.generator import step


def make_normal(rng, n):
    fields = rng.standard_normal((n, 8, 8)) * 0.1
    for _ in range(30):
        fields = step(fields)
    return fields + rng.standard_normal(fields.shape) * 0.02


def make_anomalous(rng, n):
    fields = make_normal(rng, n)
    for f in fields:
        rows = rng.integers(0, 8, size=4)
        cols = rng.integers(0, 8, size=4)
        for r, c in zip(rows, cols):
            f[r, c] = rng.choice([-1.0, 1.0]) * (0.8 + rng.normal(0, 0.1))
    return fields


def features_dynamics(fields, n_steps=8):
    """Energy e_t = mean(v_t^2) of the dynamics trajectory, t = 1..n_steps."""
    v = fields.copy()
    feats = []
    for _ in range(n_steps):
        v = step(v)
        feats.append(np.mean(v ** 2, axis=(1, 2)))
    return np.stack(feats, axis=1)


def features_raw(fields):
    """Equal-budget reference: 8 raw statistics of the initial field."""
    mean = fields.mean(axis=(1, 2))
    std = fields.std(axis=(1, 2))
    energy = np.mean(fields ** 2, axis=(1, 2))
    amax = np.abs(fields).max(axis=(1, 2))
    amin = fields.min(axis=(1, 2))
    q25 = np.quantile(fields, 0.25, axis=(1, 2))
    q75 = np.quantile(fields, 0.75, axis=(1, 2))
    row_disp = fields.std(axis=2).mean(axis=1)
    return np.stack([mean, std, energy, amax, amin, q25, q75, row_disp], axis=1)


class DiagonalMahalanobis:
    def fit(self, x):
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0) + 1e-12
        return self

    def score(self, x):
        z = (x - self.mu) / self.sd
        return np.sum(z ** 2, axis=1)


def roc_auc(y_true, scores):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    train_rng = np.random.default_rng(42)
    test_rng = np.random.default_rng(43)

    normal_train = make_normal(train_rng, 800)
    normal_test = make_normal(test_rng, 500)
    anomaly_test = make_anomalous(test_rng, 500)
    x_test = np.concatenate([normal_test, anomaly_test])
    y_test = np.concatenate([np.zeros(500), np.ones(500)]).astype(int)

    results = {}
    for name, fn in [("code8-dynamique", features_dynamics),
                     ("reference-brute", features_raw)]:
        scorer = DiagonalMahalanobis().fit(fn(normal_train))
        auc = roc_auc(y_test, scorer.score(fn(x_test)))
        results[name] = auc

    print("EXP-004 — anomalies synthétiques (protocole pré-inscrit)")
    for name, auc in results.items():
        print(f"  AUC ROC [{name}]: {auc:.4f}")
    ok = results["code8-dynamique"] >= 0.90 and \
        results["code8-dynamique"] >= results["reference-brute"] - 0.01
    print(f"  Critère de succès annoncé : {'ATTEINT' if ok else 'NON ATTEINT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
