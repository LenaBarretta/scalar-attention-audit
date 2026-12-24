"""Export one input from per-head values and a conventional output projection."""
from pathlib import Path

import numpy as np

from scalar_attention_audit import audit, project_values


def export(path, P, values, weight, bias):
    """Use pre-dropout probabilities [H,n,m] on one input. All keys are visible."""
    V = project_values(values, weight)
    D = (P @ V).sum(axis=0) + bias
    np.savez(path, P=P, V=V, D=D)
    return audit(P, V, D, relative=0.20)


if __name__ == "__main__":
    # Synthetic example. One head copies each token, the other averages them.
    m = 16
    P = np.stack([np.eye(m), np.full((m, m), 1 / m)])
    values = np.stack([np.eye(m), np.eye(m)])
    weight = np.eye(2 * m)
    bias = np.zeros(2 * m)
    folder = Path("scratch")
    folder.mkdir(exist_ok=True)
    for row in export(folder / "example.npz", P, values, weight, bias):
        print("Head", row["head"], row["single"]["status"])
