"""Numerical forms of Proposition 16 and Theorem 17, independent of the paper scripts."""
import numpy as np


def probabilities(P):
    if np.iscomplexobj(P):
        raise ValueError("Expected real probabilities.")
    P = np.asarray(P, dtype=float)
    if P.ndim < 2 or not P.size or not np.isfinite(P).all() or P.min() < 0:
        raise ValueError("Expected finite nonnegative probabilities [...,queries,keys].")
    mass = P.sum(-1, keepdims=True)
    if np.max(np.abs(mass - 1)) > 1e-6:
        raise ValueError("Rows must sum to one within 1e-6. Use pre-dropout probabilities.")
    return P / mass


def increments(m):
    return 1.0 / np.ceil(np.arange(1, m + 1) / 2)


def routing_bound(P):
    """Mean TV distance to the harmonic relaxation. Supports leading batch axes."""
    P = probabilities(P)
    levels = np.sort(P, axis=-2)[..., ::-1, :]
    prefixes = np.sort(levels, axis=-1)[..., ::-1].cumsum(-1)
    excess = prefixes - increments(P.shape[-1]).cumsum()
    return excess.max(-1).clip(min=0).mean(-1)


def direction(P, X, others):
    """Ridge witness for centered projected values. Solve in the smaller space."""
    m, d = X.shape
    ridge = (X * X).sum() / m
    if ridge == 0:
        return np.zeros((len(P), d))
    rows = [X] + [np.sqrt(m) * other for other in others]
    Z = np.concatenate(rows)
    if d <= len(Z):
        transform = np.linalg.solve(Z.T @ Z + ridge * np.eye(d), X.T).T
    else:
        # Z (Z.T Z + lambda I)^-1 = (Z Z.T + lambda I)^-1 Z.
        transform = np.linalg.solve(Z @ Z.T + ridge * np.eye(len(Z)), Z)[:m]
    return (P - P.mean(0)) @ transform


def output_bound(P, V, ref_norm, target, compensate):
    """Charge the maximum possible cancellation from each other supplied head."""
    others = [i for i in range(len(P)) if compensate and i != target]
    X = V - V.mean(1, keepdims=True)
    R = P[target]
    U = direction(R, X[target], [X[g] for g in others])
    norm = np.linalg.norm(U)
    if norm == 0:
        return 0.0
    U /= norm
    scores = U @ X[target].T
    k = min(8, scores.shape[1])
    C = scores - np.sort(scores, axis=1)[:, [-k]]
    c = np.sort(C.clip(min=0).sum(0))[::-1]
    gap = (R * C).sum() - c @ increments(len(c))
    for g in others:
        A = U @ X[g].T
        gap -= (A.max(1) - (A * P[g]).sum(1)).sum()
    if not np.isfinite(gap):
        raise ValueError("Nonfinite output bound. Check the scale of V.")
    return max(0.0, float(gap / ref_norm))
