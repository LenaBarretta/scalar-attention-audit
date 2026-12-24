"""Exact lower bound for replacing one attention head at fixed projected values.

Uses only Python's standard library. Every input float denotes its exact
binary value. The inference that produced the arrays is outside this check.
"""
from fractions import Fraction
from math import isqrt


def _integers(rows):
    """Return X and s with X=s*rows exactly, s a common power of two."""
    ratios = [[x.as_integer_ratio() for x in row] for row in rows]
    scale = max(den for row in ratios for _, den in row)
    return [[num * (scale // den) for num, den in row] for row in ratios], scale


def verify(P, V, D, U, others=()):
    """Certify relative Frobenius error in integer millionths of ||D||_F.

    P (n by m) is normalized exactly within each row. V (m by d) already
    includes the head's output projection. D (n by d) is the full reference
    output and U (n by d) is any witness. Supply nested lists of finite
    Python floats. Q may be any convex mixture of fully visible scalar heads.
    The error matrix is (P-Q)V plus (P2-Q2)V2 for each (P2,V2) in others.
    Each Q2 is arbitrary row stochastic and its projected V2 is fixed.
    """
    n, m = len(P), len(V)
    if n < 1 or m < 8 or not V[0]:
        raise ValueError("Need rows, features and at least eight keys.")
    d = len(V[0])
    for matrix, height, width in ((P, n, m), (V, m, d), (D, n, d), (U, n, d)):
        if len(matrix) != height or any(len(row) != width for row in matrix):
            raise ValueError("Inconsistent matrix shapes.")
    v, sv = _integers(V)
    u, _ = _integers(U)
    dense, sd = _integers(D)
    norm_d2 = sum(x*x for row in dense for x in row)
    norm_u2 = sum(x*x for row in u for x in row)
    if not norm_d2:
        raise ValueError("Relative error requires a nonzero dense output.")

    # Scores, row offsets and the gap use a common integer scale s_U*s_V.
    mass = [0] * m
    gap = Fraction(0)
    for row, direction in zip(P, u):
        (weights,), _ = _integers([row])
        total = sum(weights)
        if min(weights) < 0 or not total:
            raise ValueError("Expected nonnegative P with positive row sums.")
        scores = [sum(x*y for x, y in zip(direction, value)) for value in v]
        offset = sorted(scores)[-8]
        gap += Fraction(sum(x*y for x, y in zip(weights, scores)), total) - offset
        for j, score in enumerate(scores):
            mass[j] += max(0, score - offset)

    # Weak majorization bounds the centered student score by this weighted sum.
    for k, x in enumerate(sorted(mass, reverse=True)):
        gap -= Fraction(x, 1 + k//2)

    # Each other student row may put its whole mass on the largest score.
    # Convert each extra gap to the same scale s_U*s_V as the first head.
    for P2, V2 in others:
        m2 = len(V2)
        if not m2 or len(P2) != n or any(len(row) != m2 for row in P2):
            raise ValueError("Inconsistent additional routing shape.")
        if any(len(row) != d for row in V2):
            raise ValueError("Inconsistent additional projected values.")
        v2, sv2 = _integers(V2)
        extra = Fraction(0)
        for row, direction in zip(P2, u):
            (weights,), _ = _integers([row])
            total = sum(weights)
            if min(weights) < 0 or not total:
                raise ValueError("Expected nonnegative P2 with positive row sums.")
            scores = [sum(x*y for x, y in zip(direction, value)) for value in v2]
            extra += Fraction(sum(x*y for x, y in zip(weights, scores)), total) - max(scores)
        gap += extra * Fraction(sv, sv2)
    if gap <= 0 or not norm_u2:
        return 0

    # Frobenius Cauchy-Schwarz. The scale of U cancels. Compute the floor
    # of 10^6 * gap * sd / (sv * sqrt(norm_u2 * norm_d2)) without floats.
    numerator = 1_000_000 * gap.numerator * sd
    denominator = gap.denominator * sv
    return isqrt(numerator**2 // (denominator**2 * norm_u2 * norm_d2))
