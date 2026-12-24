"""Common input projection check for the six certified four-token targets.
--extract reads BERT Mini. The default exact check requires only stdlib.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,math
from local_hull import target,decode,verify,RESULTS,KEY
PROBE=RESULTS/'features.json'

def extract(cases):
    from bert_data import inputs,load,encode,BOOKS
    import numpy as np
    from scipy.special import softmax
    from scipy.linalg import qr
    ids=inputs(64,32).reshape(3,32,64)[:,8:].reshape(-1,64)
    matrices={}
    def collect(l,P,V,Q,K):
        for case in cases:
            if case['layer']!=l+1:continue
            i=list(BOOKS).index(case['book'])*24+case['window']-9
            j=4*(case['block']-1)+1
            block=V[i,case['head']-1,j:j+4]
            ref=np.array(target(case['decimal_entries']),float).reshape(4,4)
            err=np.abs(softmax(block@block.T/8,axis=-1)-ref).max()
            assert err<1e-10
            matrices[tuple(case[k] for k in KEY)]=block
    encode(load('mini'),ids,collect)
    order=[tuple(c[k] for k in KEY) for c in cases]
    all_v=np.concatenate([matrices[k] for k in order])
    _,_,perm=qr(all_v,pivoting=True,mode='economic')
    cols=perm[:24]
    square=all_v[:,cols]
    print('Condition number of chosen minor',np.linalg.cond(square))
    # Store binary FP64 values exactly with a single power-of-two denominator.
    den=max(x.as_integer_ratio()[1] for x in square.ravel())
    scaled=[[int(v*den) for v in row] for row in square]
    assert np.array_equal(square,np.array(scaled,dtype=float)/den)
    PROBE.write_text(json.dumps(dict(case_order=order,columns_zero_based=cols.tolist(),
         denominator=den,minor=scaled),indent=2))

def determinant(A):
    # Exact fraction-free elimination with row swaps, integer input.
    a=[list(r) for r in A];prev=1;sign=1
    for k in range(len(a)-1):
        ix=next((j for j in range(k,len(a)) if a[j][k]!=0),None)
        if ix is None:return 0
        if ix!=k:a[k],a[ix]=a[ix],a[k];sign*=-1
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                x=a[k][k]*a[i][j]-a[i][k]*a[k][j]
                assert x%prev==0
                a[i][j]=x//prev
        prev=a[k][k]
    return sign*a[-1][-1]

def shared(cases):
    probe=json.loads(PROBE.read_text())
    assert probe['case_order']==[[c[k] for k in KEY] for c in cases]
    assert len(set(probe['columns_zero_based']))==24 and set(probe['columns_zero_based'])<=set(range(64))
    assert len(probe['minor'])==24 and all(len(r)==24 for r in probe['minor'])
    det=determinant(probe['minor'])
    assert det!=0 and probe['denominator']>0
    print('Exact minor rank 24. Absolute determinant %.8g'%float(F(abs(det),probe['denominator']**24)))
    import itertools
    partial=[list(itertools.accumulate([F(h['weight']) for h in c['heads']])) for c in cases]
    cuts=sorted({F(0)}.union(*partial))
    assert cuts[-1]==1 and len(cuts)-1<=73
    for c,ends in zip(cases,partial):
        heads=[decode(h) for h in c['heads']]
        rec=[F(0)]*16
        for l,r in zip(cuts,cuts[1:]):
            i=next(j for j,end in enumerate(ends) if end>=r)
            rec=[base+(r-l)*v for base,v in zip(rec,heads[i])]
        assert rec==target(c['decimal_entries'])
    print('PASS. Shared limiting weights across all targets:',len(cuts)-1,'heads.')
    print('For finite heads, refine again with the recomputed barycentric coordinates.')

if __name__=='__main__':
    data=json.loads((RESULTS/'local_hull.json').read_text())
    verify(data)
    cases=data['certificates']
    if '--extract' in sys.argv:extract(cases)
    shared(cases)

