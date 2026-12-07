"""EXP-005 — MNIST pilot: Code 8 dynamics features vs equal-budget baseline.

Preregistered protocol: see PROTOCOL.md. Results: RESULTS.md.

Usage:
    python run.py /path/to/mnist.npz

The npz must contain x_train, y_train, x_test, y_test (Keras MNIST format).

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import sys

import numpy as np

from code8.generator import step

N_TRAIN, N_TEST = 2000, 1000
SEED = 42
N_STEPS = 6
LR, EPOCHS = 0.5, 200


def downsample_8x8(images):
    n = images.shape[0]
    cropped = images[:, 2:26, 2:26]
    return cropped.reshape(n, 8, 3, 8, 3).mean(axis=(2, 4))


def features_dynamics(imgs8):
    """Row and column means of the Code 8 dynamics state after n_steps."""
    v = np.clip(imgs8 * 2.0 - 1.0, -0.9, 0.9)
    for _ in range(N_STEPS):
        v = step(v)
    return np.concatenate([v.mean(axis=1), v.mean(axis=2)], axis=1)


def features_raw(imgs8):
    """Equal-budget reference: row and column means of the raw 8x8 field."""
    return np.concatenate([imgs8.mean(axis=1), imgs8.mean(axis=2)], axis=1)


def softmax_train(x, y, n_classes=10, lr=LR, epochs=EPOCHS):
    n, d = x.shape
    onehot = np.eye(n_classes)[y]
    w = np.zeros((d, n_classes))
    b = np.zeros(n_classes)
    for _ in range(epochs):
        logits = x @ w + b
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        w += lr * (x.T @ (onehot - p)) / n
        b += lr * (onehot - p).mean(axis=0)
    return w, b


def softmax_predict(x, w, b):
    return (x @ w + b).argmax(axis=1)


def balanced_accuracy(y_true, y_pred):
    accs = []
    for c in np.unique(y_true):
        mask = y_true == c
        accs.append((y_pred[mask] == c).mean())
    return float(np.mean(accs))


def main():
    if len(sys.argv) != 2:
        print("usage: python run.py /path/to/mnist.npz")
        return 2
    data = np.load(sys.argv[1])
    rng = np.random.default_rng(SEED)
    idx_train = rng.choice(len(data["y_train"]), N_TRAIN, replace=False)
    idx_test = rng.choice(len(data["y_test"]), N_TEST, replace=False)
    xtr = data["x_train"][idx_train] / 255.0
    ytr = data["y_train"][idx_train].astype(int)
    xte = data["x_test"][idx_test] / 255.0
    yte = data["y_test"][idx_test].astype(int)

    imgs8_tr, imgs8_te = downsample_8x8(xtr), downsample_8x8(xte)

    variants = {
        "code8-dynamique": features_dynamics,
        "reference-brute": features_raw,
    }
    results = {}
    for name, fn in variants.items():
        w, b = softmax_train(fn(imgs8_tr), ytr)
        pred = softmax_predict(fn(imgs8_te), w, b)
        results[name] = ((pred == yte).mean(), balanced_accuracy(yte, pred))

    raw_w, raw_b = softmax_train(xtr.reshape(len(xtr), -1), ytr)
    raw_pred = softmax_predict(xte.reshape(len(xte), -1), raw_w, raw_b)
    results["contexte-pixels-bruts"] = (
        (raw_pred == yte).mean(), balanced_accuracy(yte, raw_pred))

    print("EXP-005 — MNIST pilote (2 000 train / 1 000 test, graine 42)")
    for name, (acc, bacc) in results.items():
        print(f"  [{name}] exactitude: {acc:.4f}  équilibrée: {bacc:.4f}")
    ok = results["code8-dynamique"][0] > results["reference-brute"][0] + 0.01
    print(f"  Critère de succès annoncé : {'ATTEINT' if ok else 'NON ATTEINT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
