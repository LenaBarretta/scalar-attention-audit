"""Finite checks of column splitting with rational inputs. Python 3.10+."""
from fractions import Fraction as F
from itertools import permutations, product, combinations
from math import prod
from pathlib import Path

def grouped():
    # The column pairs are shared by all rows. Exponentiate integer powers.
    keys = ((-20, 0), (-19, -19), (20, 0))
    rows = []
    for b in [F(1,100), F(4,5), F(100)]:
        z = [sum(b**k for k in col) for col in keys]
        rows.append([x/sum(z) for x in z])
    assert all(rows[i][i] > F(t,100) for i,t in enumerate((98,60,99)))
    assert sum(rows[i][i] for i in range(3)) > F(5,2)
    print("PASS: six positions, trace above 5/2.")

def star():
    # Enumerate all allowed supports of the private-symbol example at n=3.
    # A dictionary term uses no full support here. Any two supports
    # in opposite chains must be disjoint as sets of positions.
    for R in (1,2,3):
        common = (1<<R)-1
        families = []
        for i in (1,2,3):
            choices = [(a|(b << (R*i)),F(b.bit_count(),a.bit_count()+b.bit_count()))
                       for a,b in product(range(1<<R),repeat=2) if a or b]
            families.append(choices)
        seen = set()
        for rows in product(*families):
            supports,x = zip(*rows)
            def ok(signs):
                for i,j in combinations(range(3),2):
                    a,b = supports[i],supports[j]
                    if signs[i]==signs[j]:
                        if (a&b) not in (a,b):return False
                    elif a&b:return False
                return True
            if not any(ok((0,)+t) for t in product((0,1),repeat=2)):
                continue
            seen.add(x)
        assert max(map(sum,seen))==2-F(1,R+1)
        for t in [(0,0,0),(1,0,0),(1,F(R,R+1),0)]:
            assert set(permutations(t))<=seen
    print("PASS: three private symbols, all support choices at R=1,2,3.")

def last_level(P,u=0):
    # Consecutive integer queries. Apply a lower bound independently
    # to each factor without cancelling any common entries.
    lo = [[1]*len(P[0])]+[[max(0,x-u) for x in row] for row in P]
    hi = [[1]*len(P[0])]+[[min(1,x+u) for x in row] for row in P]
    ell = len(P)
    return (max(y**(ell-1)/x**ell for x,y in zip(hi[-2],lo[-1]))
            *prod(max(b*b/(a*c) for a,b,c in zip(hi[i-1],lo[i],hi[i+1]))**i
                  for i in range(1,ell)))

def check_moments():
    # Check the worst-case example for consecutive queries.
    for n,m in product(range(2,9),range(2,9)):
        delta = F(1,8*m)
        peak = 1-(m-1)*delta
        p = [[peak if j==i%2 else delta for j in range(m)] for i in range(n)]
        assert last_level(p)==(peak/delta)**(n*n-1)
    print("PASS: 49 alternating examples for prescribed integer queries.")

def mini():
    from copy_bound import check_csv, verify
    check_csv(Path(__file__).resolve().parent / "results" / "mini_blocks.csv")
    verify()

if __name__=='__main__':
    if not __debug__: raise SystemExit('Use Python without -O')
    grouped()
    star()
    check_moments()
    mini()
