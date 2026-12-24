"""Recompute the native 64-token audit with NumPy. Writes to a new directory.
Use --exact to verify TV > .05 and output exclusions > .10 by integer arithmetic.
"""
import argparse, csv
from pathlib import Path
import numpy as np
from screen import probe
from dense_verify import verify
from native_check import verify_tv
BOOKS=[11,1342,1661]
TOKENS=64
FIRST=81
LAST=104
COUNT=LAST-FIRST+1
DIR=Path(__file__).resolve().parent
FIELDS=['model','layer','head','book','window']
METRICS=['maxima_tv','layered_tv','uniform_tv','single_lower','uniform_relative','joint_lower']

def evaluate(model,l,P,V,W,b,save=None,exact=False):
    """P [batch,head,n,m], V [batch,head,m,width], W [head*width,output]."""
    B,H,n,m=P.shape
    assert B==len(BOOKS)*COUNT and n==m==TOKENS
    X=V@W.reshape(H,V.shape[-1],-1)
    D=(P@X).sum(axis=1)+b
    for i in range(B):
        book,window=BOOKS[i//COUNT],FIRST+i%COUNT
        for h in range(H):
            sample=(model,l+1,h+1,book,window)
            archive=save is not None and sample==('mini',2,1,11,FIRST)
            a=probe(P[i],X[i],D[i],h,return_witness=archive or exact)
            if archive:
                np.savez_compressed(save/'native.npz',P=P[i],V=X[i],D=D[i],U=a['U'],J=a['J'])
            if exact:
                if a["layered_tv"]>.05:assert 20*verify_tv(P[i,h].tolist())>1
                for key,dirn in [('single_lower','U'),('joint_lower','J')]:
                    if a[key]<=.10:continue
                    others=[(P[i,g].tolist(),X[i,g].tolist()) for g in range(H)
                            if g!=h and dirn=='J']
                    floor=verify(P[i,h].tolist(),X[i,h].tolist(),D[i].tolist(),a[dirn].tolist(),others)
                    if a[key]>.20:assert floor>200000
                    if model=="mini" and l==1 and h==0:
                        assert floor > (235000 if dirn=="U" else 176000)
                    assert floor>100000 and -1e-12<=a[key]-floor/1e6<1.0001e-6
            yield dict(zip(FIELDS,sample),**{k:a[k] for k in METRICS})

def run(inputs,save,exact=False):
    if not __debug__:raise RuntimeError("Enable assertions for verification")
    import bert_data as bert
    bert.PATH=inputs
    ids=bert.inputs(64,LAST).reshape(3,LAST,64)[:,FIRST-1:].reshape(-1,64)
    save.mkdir(parents=True,exist_ok=False)
    with (save/'native.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=FIELDS+METRICS)
        out.writeheader()
        for model in ('tiny','mini'):
            bundle=bert.load(model)
            def visit(l,P,V,Q,K):
                name=f'bert.encoder.layer.{l}.attention.output.dense.'
                W=bundle[0][name+'weight'].T
                b=bundle[0][name+'bias']
                out.writerows(evaluate(model,l,P,V,W,b,save,exact))
                print('Completed',model,l+1,flush=True)
            bert.encode(bundle,ids,visit)
    summary(save/'native.csv')

def read(file):
    with file.open() as f:
        for x in csv.DictReader(f):
            yield (x['model'],*[int(x[k]) for k in FIELDS[1:]]),[float(x[k]) for k in METRICS]

def summary(file):
    rows=dict(read(file))
    assert len(rows)==1440
    heads=sorted(set(k[:3] for k in rows))
    def stats(tag,x):
        y=np.array(x)
        a,b,c,s,u,j=y.T
        assert np.isfinite(y).all() and np.min(y)>=0
        assert (a<=b+1e-12).all() and (b<=c+1e-12).all()
        assert (np.maximum(s,j)<=u+1e-11).all()
        print('%-11s'%tag,' '.join('%4d'%v for v in [(a>.05).sum(),(b>.05).sum(),(c<=.05).sum(),
          (s>.1).sum(),(u<=.1).sum(),(j>.1).sum(),((b>.05)&(u<=.1)).sum()]),
          '   ',*(f'{z:.6f}' for z in [s.min(),j.min(),u.max(),b.mean(),s.mean(),j.mean()]))
    print('model L H   max>   TV>  tvOK one>  OK   any> both   min.single min.joint max.uniform mean.TV mean.single mean.joint')
    for h in heads:stats(' '.join(map(str,h)),[v for k,v in rows.items() if k[:3]==h])
    for m in ['tiny','mini','both']:stats(m,[v for k,v in rows.items() if m in ('both',k[0])])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=DIR/'test')
    ap.add_argument('--out',type=Path,default=DIR/'native_run')
    ap.add_argument('--exact',action='store_true')
    ap.add_argument('--summary',action='store_true',help='read archived results without regeneration')
    args=ap.parse_args()
    if args.summary:summary(DIR/'results'/'native.csv')
    else:run(args.inputs,args.out,args.exact)
