"""Exact separation for the stored decimal target, normalized row by row."""
from pathlib import Path
from fractions import Fraction as F
import csv
from certify import exp_lower, UNIT, certify

def row_bounds(q,k):
    scores=[q*t for t in k]
    z=[t-max(scores) for t in scores]
    lo=[F(exp_lower(t.numerator,t.denominator),UNIT) for t in z]
    # Upper-bound e^t for t < -35 by e^-35 to limit integer sizes.
    hi=[F(UNIT,exp_lower(-t.numerator,t.denominator)) for t in (max(v,F(-35)) for v in z)]
    return [(a/sum(hi),b/sum(lo)) for a,b in zip(lo,hi)]

def check():
    with (Path(__file__).resolve().parent/'results/mini_blocks.csv').open() as file:
        r,=[r for r in csv.DictReader(file) if tuple(r[key] for key in
            ('layer','head','book','window','block'))==('2','2','1661','15','2')]
    t=list(map(F,r['matrix'].split()))
    p=[[v/sum(t[i:i+4]) for v in t[i:i+4]] for i in range(0,16,4)]
    a,b,c,d=1,3,2,0
    gap=p[c][c]-p[c][b]-F(74,1000)-2*(1-p[a][a])-2*p[b][a]-p[c][a]-2*(1-p[d][d])
    assert gap>F('0.203307') and certify(2,74)==7755
    # The coefficient range in each of the four rows is exactly 2.
    assert gap/8>F('0.025413')
    # Minimum over all common orders up to reversal, including a matching projection.
    from ordered import violations
    delta=(p[3][3]-p[3][2]-p[3][1])/2
    assert delta/4==F(1954020492027850567,88888888888888899464)
    assert F('0.02198273053')<delta/4<F('0.02198273054')
    assert min(p[0][0],p[1][1])-F(1,2)>delta
    assert (p[2][2]-p[2][3]-p[2][1])/2>F('0.168')>delta
    best=[row[:] for row in p]
    best[3][3]-=delta
    best[3][1]+=delta
    assert all(min(row)>=0 and sum(row)==1 for row in best)
    assert max(violations(best,[0,2,3,1]))==0
    assert sum(abs(x-y) for row,goal in zip(best,p) for x,y in zip(row,goal))==2*delta
    print('PASS. Exact best common-order distance:',delta/4)
    # Upper bound via THREE explicit ordinary scalar heads.
    spec=[
      ('0.6088','200 -2 2.152793 0.018480','1.784661 -200 1.768676 -1.147109'),
      ('0.2494','200 -2 0.017306 7.801166','1.005529 -200 0.114540 0.987194'),
      ('0.1418','200 -2 9.136858 1.018822','3.450867 -200 -4.194116 2.596365')]
    lo=[[F(0) for _ in range(4)] for _ in range(4)]
    hi=[[F(0) for _ in range(4)] for _ in range(4)]
    assert sum(F(m) for m,_,_ in spec)==1
    for m,q,k in spec:
        assert F(m)>0
        for i,x in enumerate(map(F,q.split())):
            for j,(u,v) in enumerate(row_bounds(x,list(map(F,k.split())))):
                lo[i][j]+=F(m)*u
                hi[i][j]+=F(m)*v
    upper=sum(max(abs(p[i][j]-t[i][j]) for t in (lo,hi)) for i in range(4) for j in range(4))/8
    assert upper<F('0.0114')
    print('PASS. Tied lower bound %.9f, three independent heads upper bound %.9f.'%(float(gap/8),float(upper)))

if __name__=='__main__':check()
