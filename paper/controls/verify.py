"""Recompute Section 8.3 summaries and the rational parts of the finite example."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction as F
from math import isfinite, prod
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
BOOKS=(11,1342,1661)
WINDOWS={(b,w) for b in BOOKS for w in range(81,105)}

def load(path):
    with path.open(encoding='utf-8') as f:
        yield from csv.DictReader(f)

def reports(paper,folder):
    orig=defaultdict(dict)
    for row in load(paper/'results/native.csv'):
        key=row['model'],int(row['layer']),int(row['head'])
        window=int(row['book']),int(row['window'])
        assert window not in orig[key]
        orig[key][window]={k:float(row[k]) for k in ('single_lower','joint_lower','uniform_relative','uniform_tv','layered_tv','maxima_tv')}
    assert len(orig)==20 and all(set(x)==WINDOWS for x in orig.values())
    counts={}
    for key,rows in sorted(orig.items()):
        counts[key]=tuple(sum(x[k]>t for x in rows.values()) for k,t in (
            ('maxima_tv',.05),('layered_tv',.05),('single_lower',.10),('joint_lower',.10)))
    print('Per-head counts: maxima TV, harmonic TV, output fixed, output rerouted')
    for key,val in counts.items(): print(*key,*val)
    total=tuple(map(sum,zip(*counts.values())))
    assert total==(865,867,273,217)
    print('Totals:',total)
    assert sum(v[2]==0 for v in counts.values())==15
    assert sum(v[3]==0 for v in counts.values())==16
    assert {k:v[2:] for k,v in counts.items() if any(v[2:])}=={
        ('mini',1,2):(72,72), ('mini',2,1):(72,72), ('mini',3,1):(72,71),
        ('mini',3,3):(56,2), ('mini',4,2):(1,0)}
    cases=defaultdict(dict)
    for r in load(folder/'windows.csv'):
        key=int(r['head']),r['model']
        window=int(r['book']),int(r['window'])
        assert window not in cases[key]
        cases[key][window]=(float(r['relative']),float(r['tv']))
    ordinary={'d1_svd','d2_svd','d4_paired','d4_svd'}
    expected={(h,name) for h in (1,4) for name in ordinary}
    expected.update((h,'uniform') for h in range(1,5))
    expected.add((4,'mixture4'))
    assert set(cases)==expected and all(set(x)==WINDOWS for x in cases.values())
    assert all(isfinite(e) and e>=0 and 0<=t<=1
               for x in cases.values() for e,t in x.values())
    for head in range(1,5):
        for w,(e,t) in cases[head,'uniform'].items():
            ref=orig['mini',2,head][w]
            assert abs(e-ref['uniform_relative'])<1e-12 and abs(t-ref['uniform_tv'])<1e-12
    fit=cases[4,'mixture4']
    seen=set()
    for r in load(paper/'results/fitted.csv'):
        w=int(r['book']),int(r['window'])
        assert w not in seen
        seen.add(w)
        assert all(abs(fit[w][j]-float(r[k]))<1e-9 for j,k in enumerate(('relative','tv')))
    assert seen==WINDOWS
    print('H, replacement, output min/mean/max (%), >20 count, TV mean/max (%), >5 TV count, output by book (%)')
    for h,name in sorted(cases):
        values=cases[h,name]
        e,t=zip(*values.values())
        print(h,name,*(f'{100*x:.6f}' for x in [min(e),mean(e),max(e)]),sum(x>.2 for x in e),
              *(f'{100*x:.6f}' for x in [mean(t),max(t)]),sum(x>.05 for x in t),
              *(f'{100*mean(values[b,w][0] for w in range(81,105)):.6f}' for b in BOOKS))
    assert max(fit,key=lambda w: fit[w][0])==max(fit,key=lambda w:fit[w][1])==(11,98)
    assert all(cases[4,'uniform'][w][0]<min(cases[h,'uniform'][w][0] for h in (1,2,3)) for w in WINDOWS)
    assert sum(fit[w][0]<orig['mini',2,1][w]['joint_lower'] for w in WINDOWS)==70
    print('Head 4, Alice 98 (relative error and mean row TV):',fit[11,98])
    for name in ('uniform','d1_svd','d2_svd','d4_paired','d4_svd'):
        for i,metric in enumerate(('output','TV')):
            dx=[fit[w][i]-cases[4,name][w][i] for w in sorted(WINDOWS)]
            print(name,metric,'better than mix4:',sum(y>0 for y in dx),'mean advantage (pp)',round(100*mean(dx),6))
    assert sum(cases[4,'d1_svd'][1661,w][0]>.2 for w in range(81,105))==16
    assert sum(e>.20 for e,_ in fit.values())==1
    for name,n in [('d4_paired',69),('d4_svd',70)]:
        score=cases[4,name]
        assert max(e for e,_ in score.values())<.20
        assert sum(score[w][0]<fit[w][0] for w in WINDOWS)==n
        assert all(score[w][1]<fit[w][1] for w in WINDOWS)

def example():
    # Compute both softmax tables exactly. Each logit is log(17) times an integer.
    idx=range(8)
    signs=[[int(i==2*h)-int(i==2*h+1) for i in idx] for h in range(4)]
    def row(powers):
        weights=[F(17)**p for p in powers]
        return [x/sum(weights) for x in weights]
    T,M=[],[]
    for i in idx:
        powers=[[s[i]*s[j] for j in idx] for s in signs]
        T.append(row(map(sum,zip(*powers))))
        M.append([sum(col)/4 for col in zip(*map(row,powers))])
        assert M[i]==[(x+F(3,8))/4 for x in T[i]]
        assert sum(T[i])==sum(M[i])==1
    t,m=T[0],M[0]
    assert t==[F(i,392) for i in (289,1,17,17,17,17,17,17)]
    assert m==[F(i,392) for i in (109,37,41,41,41,41,41,41)]
    def norm2(A):
        return sum((x-F(1,8))**2 for r in A for x in r)
    assert norm2(M)==F(516,2401) and norm2(T)==16*norm2(M)
    exp_L=m[0]*m[1]/m[2]**2
    assert 1<exp_L<m[0]/m[1]
    # Seven orthogonal zero-sum contrasts for the symmetric centered log table.
    # Exponentiating its eigenvector equations turns each into a rational identity.
    between=[[1]*(2*h)+[-h]*2+[0]*(6-2*h) for h in range(1,4)]
    contrasts=signs+between
    assert all(M[i][j]==M[j][i] for i in idx for j in idx)
    assert len({prod(r) for r in M})==1
    for k,v in enumerate(contrasts):
        assert sum(v)==0 and any(v)
        assert all(sum(x*y for x,y in zip(v,u))==0 for u in contrasts[:k])
        base=m[0]/m[1] if k<4 else exp_L
        for i in idx:
            assert prod(M[i][j]**v[j] for j in idx)==base**v[i]
    assert min(map(min,M))==min(m)
    tau=min(m)*(1-1/exp_L)
    assert tau==F(6,109)
    harmonic=sum(F(1,min(i,9-i)) for i in range(1,9))
    trace=sum(T[i][i] for i in idx)
    assert harmonic==F(25,6) and trace==F(289,49)>harmonic
    error2_T=(trace-harmonic)**2/(7*norm2(T))
    error2_M=3*tau**2/norm2(M)
    assert error2_T==F(509**2,24**2*3612)>F(3528,10000)**2
    assert error2_M==F(147**2,109**2*43)>F(2056,10000)**2
    print('Relative lower bounds: target T',float(error2_T)**.5,'target M',float(error2_M)**.5)
    print('PASS: rational constants. The arguments about all competitors are in the proof.')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paper',type=Path,default=HERE.parent,help='Path to the v0.1.0 paper directory for empirical checks')
    ap.add_argument('--weights',type=Path,default=HERE/'results')
    args=ap.parse_args()
    reports(args.paper,args.weights)
    example()
