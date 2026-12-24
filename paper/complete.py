"""Exact certificate generator. Linear programming proposes, rational arithmetic decides."""
import csv,itertools,json
from fractions import Fraction as F
from functools import reduce
from math import gcd,lcm
from local_hull import dictionary,target,solve,decode,RESULTS,KEY,KEEP
def cases():
    for name in ('tiny','mini'):
        with (RESULTS/(name+'_blocks.csv')).open() as f:
            for r in csv.DictReader(f):
                yield r
def ident(row):
    return ' '.join([row['model']]+[str(row[k]) for k in KEY])
def harmonic(p):
    maxima=sorted(map(max,zip(*[p[4*i:4*i+4] for i in range(4)])),reverse=True)
    return max(sum(maxima[:i])-b for i,b in enumerate([1,2,F(5,2),3],1))
def tied(p):
    return max(p[4*c+c]-p[4*c+b]-F(74,1000)-2*(1-p[4*a+a])-2*p[4*b+a]-p[4*c+a]-2*(1-p[4*d+d])
               for a,b,c,d in itertools.permutations(range(4)))
def make_basis(keys,D,support,p):
    heads=[]
    for i in support:
        o,g,c=D[keys[i]]
        heads.append(dict(order=o,gap_powers=g,rows=c))
    weights=solve([decode(h) for h in heads],p)
    assert min(weights)>=0
    return dict(heads=[int(i) for i in support],weights=list(map(str,weights)))
def two_pairs(keys,p):
    # Two almost block-diagonal targets have cross-masses below LP tolerance.
    # Peel off uniform noise, then a two-output map for each cross-entry.
    index={k:i for i,k in enumerate(keys)}
    terms={}
    rest=p[:]
    def debit(z,w):
        assert w>=0
        j=index[tuple(z)]
        terms[j]=terms.get(j,F(0))+w
        for h,v in enumerate(z):rest[h]-=w*F(v,12)
    debit([3]*16,min(p))
    for i,j in itertools.product(range(4),repeat=2):
        if i%2==j%2:continue
        z=[0]*16
        for h in range(4):
            t=j if h==i or h%2==j%2 else i%2
            z[4*h+t]=12
        debit(z,rest[i*4+j])
    mass=sum(rest[:4])
    assert min(rest)>=0 and mass>0
    peaks=[max([b,b+2],key=lambda j:rest[4*b+j]) for b in range(2)]
    probs=[2*rest[4*h+peaks[h%2]]/mass-1 for h in range(4)]
    for bits in itertools.product(range(2),repeat=4):
        w=mass;z=[0]*16
        for i,bit in enumerate(bits):
            u=i%2
            if bit:
                w*=probs[i];z[4*i+peaks[u]]=12
            else:
                w*=1-probs[i];z[4*i+u]=z[4*i+u+2]=6
        debit(z,w)
    assert max(map(abs,rest))==0 and sum(terms.values())==1
    return dict(heads=list(terms),weights=list(map(str,terms.values())))


def generate():
    import numpy as np
    from scipy.optimize import linprog
    from collections import Counter
    D=dictionary()
    keys=sorted(D)
    A=np.array(keys,dtype=float)/12
    stats=Counter()
    results={}
    # Separate against the full dictionary with a bounded functional.
    for r in cases():
        if float(r['mean_tv_lb'])>1e-9:continue
        p=target(r['matrix'].split())
        if harmonic(p)>0:continue
        z=np.array(p,dtype=float)
        c=np.r_[-z[KEEP],1.]
        a=np.c_[A[:,KEEP],-np.ones(len(A))]
        opt=dict(primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10)
        dual=linprog(c,A_ub=a,b_ub=np.zeros(len(A)),bounds=[(-1,1)]*12+[(None,None)],
                         options=opt,method='highs-ds')
        assert dual.success
        if dual.fun<-1e-10:
            w=np.zeros(16)
            w[KEEP]=dual.x[:-1]
            frac=[F(float(t)).limit_denominator(10000) for t in w]
            scale=lcm(*(v.denominator for v in frac))
            row=[int(v*scale) for v in frac]
            bound=F(int(round((A@np.array(row)).max()*12)),12)
            gap=sum(x*y for x,y in zip(p,row))-bound
            assert gap>0
            res=dict(normal=row,upper=str(bound))
            cls='OUT'
        else:
            primal=linprog(np.zeros(len(A)),A_eq=A.T,b_eq=z,bounds=(0,None),
                         method='highs-ds',options=opt)
            assert primal.success
            ix=np.flatnonzero(primal.x>0)
            if len(ix)==13:res=make_basis(keys,D,ix,p)
            else:res=two_pairs(keys,p)
            cls='IN'
        stats[r['model'],cls,tied(p)>0]+=1
        results[ident(r)]=res
        if len(results)%50==0: print(len(results),stats,flush=True)
    print(stats)
    (RESULTS/'classification.json').write_text(json.dumps(results,separators=(',',':')))
if __name__=='__main__':generate()
