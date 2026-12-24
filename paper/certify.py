"""Rational certificates for the scalar attention cuts. Python 3, standard library.
Endpoint h >= 4 uses 1/(1+exp(4)). For 0 <= h <= 4, L >= 32
use h^2 exp(-h)/28 <= 4/(28 exp(2)). Both are below 1/49.
Unit for intercepts is 1/1000. No floating point operations.
"""
from functools import lru_cache

CUTS = {2:74, 4:63, 8:56, 16:50, 32:46, 64:42, 128:39,
        256:37, 512:34, 1024:32, 10000:27, 100000:24}
DEN = 1 << 26
UNIT = 1 << 96

@lru_cache(None)
def exp_lower(a, b=DEN):
    """0 <= return value / UNIT <= exp(a/b), via (1+x/m)^m."""
    assert b > 0
    z = UNIT + (a*UNIT)//(b<<28)
    if z <= 0:
        return 0
    for _ in range(28):
        z = z*z//UNIT
    return z

def certify(lam, intercept):
    assert 49 * intercept >= 1000
    assert exp_lower(4,1) >= 48*UNIT and exp_lower(2,1) >= 7*UNIT
    todo = [(0,4*DEN,0,32*DEN)]
    nodes = 0
    while todo:
        h,k,l,r = todo.pop()
        nodes += 1
        if h >= r:
            continue
        z = exp_lower(-k*k,DEN*(l-k)) if l>k else 0
        gnum = UNIT-z
        gden = UNIT+exp_lower(h)+z
        v = exp_lower(-r)
        # gnum/gden - lam*v/(UNIT+v) <= intercept/1000
        if (1000*gnum-intercept*gden)*(UNIT+v) <= 1000*lam*v*gden:
            continue
        assert max(k-h,r-l)>1, (lam,intercept,h,k,l,r)
        if k-h>r-l:
            t=(h+k)//2
            todo.extend(((h,t,l,r),(t,k,l,r)))
        else:
            t=(l+r)//2
            todo.extend(((h,k,l,t),(h,k,t,r)))
    return nodes

if __name__ == '__main__':
    for lam,intercept in CUTS.items():
        print(lam,intercept,certify(lam,intercept))
