"""Exact verification. Standard library, Python 3.10+, run without -O."""
import json, itertools, sys, subprocess
from collections import Counter
from fractions import Fraction as F
from math import factorial
from pathlib import Path
from ordered import best_common_order,violations
from complete import cases, ident, harmonic, tied, target, RESULTS, dictionary, solve
ROOT=Path(__file__).resolve().parent

def ordered_scalar():
    # Lemma 6. Polynomials in b in order of increasing degree.
    def add(*ps):
        return [sum(p[j] for p in ps if j<len(p)) for j in range(max(map(len,ps)))]
    def mul(*ps):
        ans=[F(1)]
        for p in ps:
            conv=[F(0)]*(len(ans)+len(p)-1)
            for i,a in enumerate(ans):
                for j,b in enumerate(p):
                    conv[i+j]+=a*b
            ans=conv
        return ans
    W=[5,2,F(1,2),F(1,12),F(1,120)]
    Q=add([6],[0]+W)
    U=mul([6],add([1],W))
    assert Q==[F(6-j,factorial(j)) for j in range(6)]
    P=add(mul([42],Q,add(U,Q)),mul([-6,1],W,W,add(U,mul([5],Q))))
    for a,r,d,c in [(4,3,1,2),(10,2,3,2),(8,3,3,8)]:
        f=[a]+[0]*(r-1)+[-1]
        P=add(P,mul([0]*d+[F(-1,c)],f,f))
    assert len(P)==15 and min(P)==F(1,345600)
    m=8
    row=[F(a,4*m+9) for a in [16]+[4]*(m-2)+[1]]
    assert sum(row)==1 and 2*(m-1)*(row[-2]-row[-1])==F(42,41)
    print('PASS: polynomial certificate for seven keys and rational witness at eight.')

def direct_dictionary():
    # Direct two-chain definition, independent of the dominant-gap enumeration.
    pts=set()
    for order in itertools.permutations(range(4)):
        for h in (1,2,3):
            supports=[order]+[order[:j] for j in range(1,h+1)]+[order[j:] for j in range(h,4)]
            rows=[tuple(12//len(S) if j in S else 0 for j in range(4)) for S in supports]
            pts.update(a+b+c+d for a,b,c,d in itertools.product(rows,repeat=4))
    def vertex(x):
        S=[tuple(j for j in range(4) if x[4*i+j]) for i in range(4)]
        return ((len({s for s in S if len(s)==1})==2 and all(len(s)<4 for s in S))
                or (len(set(S))==1 and len(S[0])==1))
    assert pts==set(dictionary()) and len(pts)==9165
    assert sum(map(vertex,pts))==2248
    print('PASS: 9165 generators and 2248 vertices from independent enumerations.')
    return sorted(pts)

def check_results():
    keys=direct_dictionary()
    cert=json.loads((RESULTS/'classification.json').read_text())
    counters=Counter(); ids=set(); bounds={}; small=F(100)
    at02=at05=at114=trace=fast=0; orders=Counter(); selected={}
    for row in cases():
        case=ident(row)
        assert case not in ids
        ids.add(case)
        p=target(row['matrix'].split())
        model=row['model']
        trace+=sum(p[::5])>3
        gap=harmonic(p)
        if gap>0:
            fast+=gap/4>F('0.0114')
            assert case not in cert
            counters[model,'harmonic']+=1
            continue
        z=cert.pop(case)
        if 'normal' in z:
            w=tuple(z['normal'])
            assert len(w)==16 and all(type(t)==int for t in w)
            if w not in bounds:
                bounds[w]=F(max(sum(x*y for x,y in zip(w,v)) for v in keys),12)
            assert F(z['upper'])==bounds[w]
            violation=sum(x*y for x,y in zip(p,w))-bounds[w]
            assert violation>0
            small=min(small,violation)
            osc=max(max(w[i:i+4])-min(w[i:i+4]) for i in range(0,16,4))
            at114+=violation/(4*osc)>F("0.0114")
            at02+=violation/(4*osc)>F(2,100)
            at05+=violation/(4*osc)>F(5,100)
            label='excluded' 
        else:
            W=[F(t) for t in z['weights']]
            H=[keys[j] for j in z['heads']]
            assert len(H)==len(W) and min(W)>=0 and sum(W)==1
            assert all(sum(x*y for x,y in zip(W,v))==12*a for v,a in zip(zip(*H),p))
            if len(W)==13:
                assert min(W)>0 and solve([[F(x,12) for x in h] for h in H],p)==W
            else:
                # Uniform interior component in two near-degenerate cases.
                assert any(h==(3,)*16 and w>0 for h,w in zip(H,W))
            label='interior'
            rows=[p[i:i+4] for i in range(0,16,4)]
            gap,order=best_common_order(rows)
            assert gap!=0
            orders[model,gap<0]+=1
            if gap>0:
                massgap=min(violations(rows,o)[0] for o in itertools.permutations(range(4)))
                assert massgap>0
                if case=='mini 2 2 1661 15 2':assert massgap>F('0.703447')
            if tied(p)>0:
                assert gap>0
                selected[case]=row['matrix'].split()
        counters[model,label]+=1
        if tied(p)>0:counters[model,'cut and '+label]+=1
    assert not cert and len(ids)==21600
    for example in json.loads((RESULTS/'local_hull.json').read_text())['certificates']:
        assert example['decimal_entries']==selected.pop(ident(example))
    assert not selected
    print(counters)
    print('Common order among the 78 interior points:',orders)
    assert orders==Counter({('tiny',True):7,('tiny',False):8,('mini',True):7,('mini',False):56})
    assert (trace,fast,at114)==(21177,21060,255)
    print("Trace exclusions and TV exclusions at 0.0114:",trace,fast+at114)
    assert (at02,at05)==(232,149)
    print('Additional TV exclusions at 0.02 and 0.05:',at02,at05)
    print('Smallest positive stored separation in given normalizations:',float(small))
    assert counters==Counter({('tiny','harmonic'):4245,('tiny','excluded'):60,('tiny','interior'):15,
        ('mini','harmonic'):16996,('mini','excluded'):221,('mini','interior'):63,
        ('mini','cut and interior'):6,('mini','cut and excluded'):17})
    print('PASS: all 21600 stored rational targets classified.')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use normal Python without -O')
    ordered_scalar();check_results()
    from compare import main as compare_results
    compare_results(False)
    for f in ['native_check.py','splitting.py','check_local.py','shared.py','rational_example.py']:
        subprocess.run([sys.executable,'-B','-S',str(ROOT/f)],check=True,cwd=ROOT)
    print('PASS: every certificate accepted.')

