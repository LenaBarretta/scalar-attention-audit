"""Exact test of a fixed order through 7 keys and of the two-chain polytope for all m."""
from fractions import Fraction as F
from itertools import permutations
def violations(rows,order):
    m=len(order)
    left=[0]*(m+1);right=[0]*(m+1)
    max_mass=0
    for row in rows:
        p=[row[j] for j in order]
        a=[0]+[j*max(0,p[j-1]-p[j]) for j in range(1,m)]
        b=[0]+[(m-j)*max(0,p[j]-p[j-1]) for j in range(1,m)]
        max_mass=max(max_mass,sum(a)+sum(b))
        L=R=0
        for j in range(1,m):
            L+=a[m-j]; R+=b[j]
            left[m-j]=max(left[m-j],L)
            right[j+1]=max(right[j+1],R)
    cross=max([0]+[left[s]+right[s] for s in range(2,m)])
    return max_mass-1,cross-1

def best_common_order(rows):
    m=len(rows[0])
    if m>7 or m<2:raise ValueError('Exact ordered-hull test requires 2 to 7 columns.')
    if not all(len(x)==m and min(x)>=0 and sum(x)==1 for x in rows):
        raise ValueError('Expected exact probability rows')
    values=[(max(violations(rows,o)),o) for o in permutations(range(m)) if o[0]<o[-1]]
    return min(values)
if __name__=='__main__':
    import json
    from complete import cases,target,ident,tied,RESULTS
    cert=json.loads((RESULTS/'classification.json').read_text())
    from collections import Counter
    counts=Counter()
    for row in cases():
        if 'heads' not in cert.get(ident(row),{}):continue
        p=target(row['matrix'].split())
        rows=[p[i:i+4] for i in range(0,16,4)]
        gap,o=best_common_order(rows)
        only=min(violations(rows,v)[0] for v in permutations(range(4)))
        counts[row['model'],(gap>0)-(gap<0),only>0]+=1
        if tied(p)>0:print(ident(row),o,float(gap),float(only),float(gap/32))
    print(counts)
