"""Screen scalar attention replacements for one input, without training."""
import numpy as np
from ._bounds import probabilities, routing_bound, output_bound

__all__ = ["audit", "project_values", "routing_bound"]

_SCOPE = (
    "Only unmasked scalar softmax mixtures are tested. Each component uses the same "
    "fully visible keys in every row and no additive score bias. "
    "Convex mixture weights are shared across rows."
)
_MASK_WARNING = (
    "All entries above the diagonal are zero. This pattern can arise from a "
    "causal mask or from copying. The result does not rule out masked replacements."
)


def _real(x, name):
    if np.iscomplexobj(x):
        raise ValueError(f"{name} must be real.")
    x = np.asarray(x, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be nonempty and finite.")
    return x


def project_values(values, weight):
    """Apply blocks of an output projection in [out, heads * width] convention.

    values holds one input [heads, keys, width]. The result is [heads, keys, out].
    Add a shared output bias only once, when constructing D.
    """
    v = _real(values, "values")
    w = _real(weight, "weight")
    if v.ndim != 3 or w.ndim != 2 or w.shape[1] != v.shape[0] * v.shape[2]:
        raise ValueError("Use values [heads,keys,width] and weight [out,heads*width].")
    return v @ w.T.reshape(v.shape[0], v.shape[2], w.shape[0])


def _decision(lo, hi, budget):
    if not np.isfinite([lo, hi]).all() or lo > hi + 1e-9:
        raise ValueError("Inconsistent bounds. Check numerical precision and inputs.")
    if lo > budget + 1e-9:
        status = "ruled_out"
    elif hi < budget - 1e-9:
        status = "uniform_fits"
    else:
        status = "unresolved"
    return dict(lower=float(lo), uniform_error=float(hi), budget=float(budget), status=status)


def audit(P, V=None, D=None, *, tv=0.05, relative=0.10, head=None):
    """Return a list of numerical decisions, one per candidate head.

    Each record's replacement_scope describes the tested scalar mixtures.
    All rows see the same keys within each component, with no additive score
    bias and one convex weighting shared across rows. A masked target is
    allowed, but the replacement must be unmasked. The warnings list flags
    possible causal structure in square inputs. It cannot determine whether
    a mask was used.

    Use one fixed input. P is [heads,n,m] or [n,m], V contains fixed projected
    values [heads,m,d] or [m,d]. For multiple heads, supply all heads together.
    D is the pre-residual output [n,d], including bias. If omitted the bias is
    assumed zero. Select a single one-based head with head=1, etc.
    """
    if not 0 <= tv <= 1 or not 0 <= relative < np.inf:
        raise ValueError("Use TV in [0,1] and a finite nonnegative relative tolerance.")
    P = probabilities(P)
    if P.ndim == 2:
        P = P[None]
    if P.ndim != 3:
        raise ValueError("Select one input. P must be [heads,n,m] or [n,m].")
    H, n, m = P.shape
    if head is not None and (not isinstance(head, (int, np.integer)) or not 1 <= head <= H):
        raise ValueError(f"Head numbers range from 1 to {H}.")
    if V is None and D is not None:
        raise ValueError("D requires projected values V.")
    if V is not None:
        V = _real(V, "V")
        if V.ndim == 2:
            V = V[None]
        if V.ndim != 3 or V.shape[:2] != (H, m):
            raise ValueError(f"Expected V with shape [{H},{m},d].")
        projected = (P @ V).sum(0)
        D = projected if D is None else _real(D, "D")
        if D.shape != projected.shape:
            raise ValueError(f"Expected D with shape {projected.shape}.")
        if H > 1:
            residual = D - projected
            scale = max(np.max(np.abs(D)), np.max(np.abs(projected)), 1e-15)
            if np.max(np.abs(residual - residual.mean(0))) > 1e-5 * scale:
                raise ValueError("D differs from sum_h P_h V_h by more than a shared bias. "
                                 "Check projection, batch axis and residual connection.")
        ref_norm = np.linalg.norm(D)
        if not np.isfinite(ref_norm) or ref_norm == 0:
            raise ValueError("Relative error needs a finite nonzero reference norm. "
                             "Supply only P to screen routing.")
    results = []
    for h in range(H) if head is None else [int(head) - 1]:
        diff = P[h] - 1.0 / m
        row = {
            "head": h + 1,
            "replacement_scope": _SCOPE,
            "warnings": [],
            "mean_tv": _decision(routing_bound(P[h]), np.abs(diff).sum() / (2 * n), tv),
        }
        # Check exact zeros without allocating a second n-by-n matrix.
        if n == m and n > 1 and not any(P[h, i, i + 1:].any() for i in range(n - 1)):
            row["warnings"].append(_MASK_WARNING)
        if V is not None:
            uniform = np.linalg.norm(diff @ V[h]) / ref_norm
            single = output_bound(P, V, ref_norm, h, False)
            if H > 1:
                joint = output_bound(P, V, ref_norm, h, True)
                row["compensated"] = _decision(joint, uniform, relative)
                # Leaving the other heads fixed is one allowed compensation.
                single = max(single, joint)
            row["single"] = _decision(single, uniform, relative)
        results.append(row)
    return results
