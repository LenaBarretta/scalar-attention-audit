"""Exact verification of Proposition 18 (Section 8.5). Python 3.10+.

Without arguments, check the constants for every stochastic table within
one millionth of the printed matrix in each cell. Pass results/mini_blocks.csv
to check the source data as well. The proof uses integer and rational
arithmetic. Add --boxes to recheck the 151.5 billion threshold by subdivision.

Use one fully visible scalar softmax head, no additive biases, a common
count N, arbitrary keys shared across rows and mean row TV at most 0.0114
after aggregating by symbol. The lower bound covers all permutations
of 1,2,3,4. The upper construction chooses new queries and uses keys that
can depend on the target. See Section 8.5 for the mathematical inequalities.
"""
import argparse
import csv
from fractions import Fraction as F
from itertools import permutations
from math import prod

M = ((970395,      2,  22997,   6605),
     (    14, 999919,     32,     36),
     (534563,    129, 401472,  63836),
     (449510,    414, 186900, 363176))
SCALE = 10**6
B = 45_600
A = (2, 4, 6, 3)
P = (2, 1, 3, 2, 4, 3)
CELLS = ((0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2))
HARD = (1, 3, 2, 0)  # One-based row order 2,4,3,1.


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def powers(values, exponents):
    check(len(values) == len(exponents), "Dimension mismatch")
    return prod(x**p for x, p in zip(values, exponents))


def endpoints(order):
    d = [M[i][i] - 1 for i in order]
    a = [M[order[i]][order[j]] + 1 for i, j in CELLS]
    check(min(d) > B and min(a) > 0, "A log argument could vanish")
    return d, a


def other_order(order):
    """Bound all denominator increases by one tangent plane to sum p log."""
    d, a = endpoints(order)
    t = 11500
    z = [max(v, t*p) for v, p in zip(a, P)]
    # For x >= 0, sum x <= B, concavity of log gives
    # sum p log((a+x)/z) <= sum p(a+x-z)/z <= sum (a+x-z)/t <= 0.
    # If z=a>t*p the difference is x>=0. Otherwise p/z=1/t.
    # Retain the nonnegative slack in the log bound and use exp(t) >= 1+t.
    slack = sum(z) - sum(a) - B
    check(slack >= 384, "Insufficient slack for the tangent plane")
    return F(powers([u - B for u in d], A), powers(z, P)) * (1 + F(slack, t))


def weighted_order():
    """Special order 2431. Use a weighted average of columns 2, 3 and 4."""
    d, a = endpoints(HARD)
    u, v, w, z = d
    h, b, c, f = SCALE-u, a[1], a[2], a[5]
    row2 = [M[HARD[1]][j]-1 for j in HARD[1:]]
    row3 = [M[HARD[2]][j]+1 for j in HARD[1:]]
    s, t, l = row3
    check((u, v, w, z) == (999918, 363175, 401471, 970394), "Diagonal")
    check((h, b, c, f) == (82, 415, 186901, 22998), "Neighbor bounds")
    check(row2 == [v, 186899, 449509] and row3 == [63837, 401473, 534564],
          "Rows 2 and 3")
    # Q is in millionths. B2 >= sum(Q2j^2/Q3j, j=2..4)/(SCALE-Q11).
    # For any row 3 error e, 1/(a_j+e) >= s/(a_j*(s+e)) for a_j>=s.
    # Of all decreases spending <= e2, putting all on column 2 minimizes
    # sum_j (row2[j]-decrease[j])^2 / row3[j] by the next ratio test.
    check(0 < s <= min(t, l) and min(row2) > B, "Quadratic endpoints")
    check(F(v-B, s) > max(F(row2[1], t), F(row2[2], l)), "Quadratic minimum")
    K = s * (F(row2[1]**2, t) + F(row2[2]**2, l))
    check(c > 3*(b+B), "Q21 and Q23 pair allocation")
    # Sufficient lower curvature bounds for the four summands of log H.
    # In row 2 the extra term has curvature
    # 4*(K-x^2)/(x^2+K)^2 >= -4/x^2 for x=v-e2.
    check(u-B > h+B and v-B > 2*(b+B) and
          2*(w-B)**2 > 6*(s+B)**2 and z-B > f+B, "Log convexity")
    y = (22479, 11854, 0, 11267)
    check(sum(y) == B and min(y) >= 0, "Weighted tangent point")
    i, j, k, m = y
    A2 = (v-j)**2 + K
    H = F((u-i)**2 * A2**2 * (w-k)**6 * (z-m)**3,
          (h+i)**2 * (b+j) * c**3 * (s+k)**2 * (l+k)**4 * (f+m)**3)
    g = (F(2,u-i) + F(2,h+i), F(4*(v-j),A2) + F(1,b+j),
         F(6,w-k) + F(2,s+k) + F(4,l+k), F(3,z-m) + F(3,f+m))
    delta = B*max(g) - sum(gi*yi for gi, yi in zip(g, y))
    check(0 <= delta < 1, "Weighted tangent loss")
    return H * (1-delta)


def direct_boxes():
    """Optional independent check of the weighted quotient, without log convexity."""
    # Clear the denominator of K. All numbers below are integers.
    S = 401473*534564
    KS = 63837*(186899**2*534564 + 449509**2*401473)
    stack = [((0,0,0,0), (B,B,B,B))]
    visited = leaves = 0
    while stack:
        lo, hi = stack.pop()
        remaining = B - sum(lo)
        if remaining < 0:
            continue
        # Each feasible real point satisfies e_i <= lo_i + remaining.
        # H is decreasing in each coordinate, so testing the upper corner
        # certifies the entire clipped box. The children overlap at mid.
        hi = tuple(min(x+remaining, y) for x,y in zip(lo,hi))
        visited += 1
        i,j,k,m = hi
        top = (999918-i)**2*((363175-j)**2*S+KS)**2*(401471-k)**6*(970394-m)**3
        bottom = ((82+i)**2*(415+j)*186901**3*(63837+k)**2
                  * (534564+k)**4*(22998+m)**3*S*S)
        if top > 151_500_000_000 * bottom:
            leaves += 1
            continue
        axis = max(range(4), key=lambda q: hi[q]-lo[q])
        check(hi[axis]-lo[axis] > 1, "Unresolved weighted box")
        mid = (lo[axis]+hi[axis])//2
        stack.append((lo, (*hi[:axis],mid,*hi[axis+1:])))
        stack.append(((*lo[:axis],mid,*lo[axis+1:]),hi))
    check((visited, leaves) == (978_691, 489_346), "Unexpected subdivision")
    print(f"PASS: H > 151,500,000,000 by subdivision for order 2431 "
          f"({visited:,} boxes, {leaves:,} certified leaves).")


def free_queries():
    """Check the sufficient 52-copy construction on the entire rounding box."""
    # e > 27/10 by the first six terms of the exponential series.
    t = F(10, 27)
    check(1 + 1 + F(1, 2) + F(1, 6) + F(1, 24) + F(1, 120) > 1/t,
          "Exponential series")
    D = 10000
    check(2*(1+25) == 52 and 4*(1+25) == 104, "Position counts")
    for strong, weak in zip(M[:2], M[2:]):
        check(min(strong) - 1 > SCALE*t**14, "Strong target may be too small")
        check(F(weak[1] + 1, SCALE) < F(1, 47), "Wrong sign of mass transfer")
        # All four w_j are nondecreasing in each input entry.
        # The endpoints bound them even if these corners are not stochastic.
        for radius in (-1, 1):
            v = [F(x + radius, SCALE) for x in weak]
            z = [v[0] + v[1] - F(1, 47), F(1, 47), v[2], v[3]]
            w = [(48*x - 1)/25 for x in z]
            check([1 + 25*x for x in w] == [48*x for x in z], "Weak weights")
            check(t**12 < F(1, 1200) < min(w) <= max(w) < F(24, 25),
                  "Wrong sign or range of weak keys")
    # (24/25)^D <= (24/25)^1000 and t^(12D) <= t^24.
    check(D >= 1000 and 12*D >= 24, "Power comparison")
    strong_bound = 100*F(24, 25)**1000 + 104*t**24
    check(strong_bound < F(1, 100000), "Strong row error")
    weak_bound = F(1, 47) + (F(56, D) + 104*t**12)/48
    mean = (F(1, 100000) + weak_bound)/2
    check(mean < F("0.010709") < F("0.0114"), "Mean error")
    return mean


def check_csv(path):
    keys = ("model", "layer", "head", "book", "window", "block")
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if tuple(r[k] for k in keys) == ("mini", "2", "2", "1661", "15", "2")]
    check(len(rows) == 1, "Target must be unique")
    cells = list(map(F, rows[0]["matrix"].split()))
    check(len(cells) == 16 and min(cells) > 0, "Bad target")
    deviations = []
    for i, printed in enumerate(M):
        raw = cells[4*i:4*i+4]
        deviations.extend((abs(v/sum(raw) - F(p, SCALE)), i+1, j+1)
                          for j, (v, p) in enumerate(zip(raw, printed)))
    worst, i, j = max(deviations)
    check(worst < F(1, 2*SCALE), "Rounding failed")
    print(f"PASS: all 16 normalized CSV entries within 0.5 millionths. Largest at ({i},{j}).")


def verify():
    """Check every order and the construction, without using a solver."""
    check(B == 4 * SCALE * F("0.0114"), "Error budget")
    check(sum(A) == sum(P) == 15, "Total degrees")
    check(tuple(sum(p for p, (i, j) in zip(P, CELLS) if i == h)
                for h in range(4)) == A, "Row normalization exponents")
    bounds = {pi: other_order(pi) for pi in permutations(range(4)) if pi != HARD}
    check(len(bounds) == 23 and min(bounds.values()) > 312_783_659_069, "Other orders")
    bounds[HARD] = weighted_order()
    check(len(bounds) == 24 and 151_552_772_967 < min(bounds.values()) < 151_552_772_968,
          "Lower bound across the 24 orders")
    free_queries()
    print("PASS: 23 orders other than 2431 give N > 312,783,659,069.")
    print("PASS: all 24 orders require N >= 151,552,772,968 per symbol.")
    print("PASS: 52 copies per symbol suffice at mean TV < 0.010709 with free queries.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="Path to results/mini_blocks.csv")
    parser.add_argument("--boxes", action="store_true",
                        help="Also check H > 151.5 billion by subdivision")
    args = parser.parse_args()
    if args.csv:
        check_csv(args.csv)
    verify()
    if args.boxes:
        direct_boxes()


if __name__ == "__main__":
    main()
