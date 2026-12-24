"""Exact certificates for the closed convex hull of untied scalar heads.

The shared keys, in the specified order, start at 0 and have consecutive
gaps T**p. A negative row code -k means a uniform prefix of length k.
A positive code k means a uniform suffix of length k. Code 0 means all
columns, with query zero. For a boundary gap exponent b, choose query
sign(code)*T**(1/2-b). Every internal gap then has vanishing scaled
size and the first excluded gap diverges. These are limiting heads.

Generate with NumPy and SciPy. Verify with python3 local_hull.py --verify
using the standard library and the embedded decimal targets alone.
"""
import argparse
import csv
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ("layer", "head", "book", "window", "block")
COLUMNS = (1, 2, 3, 4)
KEEP = [i for i in range(16) if i % 4 != 3]

def check(ok, detail):
    if not ok:
        raise ValueError(detail)

def dictionary():
    out = {}
    for order in itertools.permutations(COLUMNS):
        if order[0] > order[-1]:
            continue
        for powers in itertools.permutations((1, 2, 3)):
            codes = [-1, 1, 0]
            for k in (2, 3):
                if powers[k-1] > max(powers[:k-1]):
                    codes.append(-k)
                if powers[3-k] > max(powers[4-k:]):
                    codes.append(k)
            rows = {}
            for code in codes:
                support = order[: -code] if code < 0 else order[-code:]
                rows[code] = tuple(12//len(support) if j in support else 0
                                   for j in COLUMNS)
            for choice in itertools.product(codes, repeat=4):
                vec = sum((rows[c] for c in choice), ())
                out.setdefault(vec, (order, powers, choice))
    return out

def target(strings):
    check(len(strings) == 16 and all(isinstance(s, str) for s in strings), "target")
    nums = list(map(F, strings))
    check(min(nums) > 0, "nonpositive target")
    return [v/sum(nums[4*(i//4):4*(i//4)+4]) for i,v in enumerate(nums)]

def solve(heads, p):
    # Twelve independent row coordinates and one affine coordinate.
    check(len(heads) == 13, "expected 13 heads")
    a = [[v[i] for v in heads]+[p[i]] for i in KEEP]+[[F(1)]*14]
    for i in range(13):
        pivot = next((j for j in range(i,13) if a[j][i]), None)
        check(pivot is not None, "affine rank below 12")
        a[i],a[pivot] = a[pivot],a[i]
        a[i] = [x/a[i][i] for x in a[i]]
        for j in range(13):
            if i != j and a[j][i]:
                a[j] = [x-a[j][i]*y for x,y in zip(a[j],a[i])]
    return [row[-1] for row in a]

def decode(head):
    order, powers, rows = (head[k] for k in ("order","gap_powers","rows"))
    check(all(type(i) is int for i in [*order,*powers,*rows]), "integer codes")
    check(sorted(order) == list(COLUMNS) and sorted(powers)==[1,2,3], "ordering")
    check(len(rows)==4, "row count")
    v = []
    for code in rows:
        check(-3 <= code <= 3, "illegal row code")
        keys = order if code <= 0 else order[::-1]
        gaps = powers if code <= 0 else powers[::-1]
        size = abs(code) or 4
        if size != 4:
            check(all(x < gaps[size-1] for x in gaps[:size-1]), "gap fails")
        v.extend(F(int(j in keys[:size]), size) for j in COLUMNS)
    return v

def verify(data):
    check(data["dictionary_size"] == len(dictionary()) == 9165, "dictionary size")
    cases = data["certificates"]
    check(data["screened_count"]==23 and len(cases)==6, "counts")
    ids = set()
    smallest = F(1)
    for case in cases:
        key = tuple(case[k] for k in KEY)
        check(key not in ids and case["model"]=="mini", "case identifier")
        ids.add(key)
        p = target(case["decimal_entries"])
        # Exact four-token cut, and all harmonic subset inequalities.
        row=[p[4*i:4*i+4] for i in range(4)]
        gap=max(row[c][c]-row[c][b]-F(74,1000)-2*(1-row[a][a])
                -2*row[b][a]-row[c][a]-2*(1-row[d][d])
                for a,b,c,d in itertools.permutations(range(4)))
        check(gap>F(1,10**7),"tied cut did not exclude target")
        maxima=sorted(map(max,zip(*row)),reverse=True)
        check(all(sum(maxima[:i])<=v for i,v in enumerate([1,2,F(5,2),3],1)), "harmonic")
        vectors = [decode(h) for h in case["heads"]]
        weights = [F(h["weight"]) for h in case["heads"]]
        check(len(weights)==13 and min(weights)>0 and sum(weights)==1, "weights")
        check(solve(vectors,p)==weights and case["affine_dimension"]==12, "basis")
        reconstructed = [sum(w*x for w,x in zip(weights,col)) for col in zip(*vectors)]
        check(reconstructed==p, "matrix mismatch")
        smallest = min(smallest,min(weights))
        print(*key, "rank 13, min weight", float(min(weights)))
    print("PASS 6 cases, 78 heads, affine dimension 12, smallest weight",float(smallest))

def generate():
    import numpy as np
    from scipy.optimize import linprog
    D = dictionary()
    keys = sorted(D)
    A = np.asarray(keys,dtype=float)/12
    with (RESULTS/"mini_blocks.csv").open(encoding="utf8",newline="") as f:
        cases = [r for r in csv.DictReader(f) if float(r["margin"])>1e-7
                 and float(r["mean_tv_lb"])<1e-13]
    certs = []
    for r in sorted(cases,key=lambda r:-float(r["margin"])):
        strings = r["matrix"].split()
        p = target(strings)
        res = linprog(np.zeros(len(A)), A_eq=A.T,b_eq=np.array(p,dtype=float),
                      bounds=(0,None),method="highs",
                      options={"primal_feasibility_tolerance":1e-10})
        if not res.success:
            continue
        support = [keys[i] for i in np.flatnonzero(res.x>0)]
        weights = solve([[F(x,12) for x in v] for v in support],p)
        heads = [dict(order=o,gap_powers=g,rows=c,weight=str(w))
                 for (o,g,c),w in zip((D[v] for v in support),weights)]
        certs.append(dict(model=r["model"],**{k:int(r[k]) for k in KEY},
                          decimal_entries=strings,affine_dimension=12,heads=heads))
    return dict(dictionary_size=len(D),screened_count=len(cases),
                description="Untied scalar limits. Decimal rows normalized exactly. Columns 1 to 4. Negative codes select a prefix, positive a suffix, zero all columns.",
                certificates=certs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    path = RESULTS/"local_hull.json"
    if parser.parse_args().verify:
        verify(json.loads(path.read_text(encoding="utf8")))
    else:
        text = json.dumps(generate(),indent=2)+"\n"
        verify(json.loads(text))
        path.write_text(text,encoding="utf8")
