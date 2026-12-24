"""Controls for Sec. 8.3. Requires the unmodified Scalar Attention Audit v0.1.0 paper/ directory."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
for name in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import softmax

BOOKS = (11,1342,1661)
HERE = Path(__file__).resolve().parent
PREF = 'bert.encoder.layer.1.attention.'
# Two initializations for a single width-four softmax, reported separately.
# The smaller widths are secondary controls, with no selection on evaluation windows.
CASES = [(4,4,'paired'),(1,4,'paired'),(4,4,'svd'),(1,4,'svd'),
         (1,2,'svd'),(4,2,'svd'),(4,1,'svd'),(1,1,'svd')]

def make_batch(bundle,ids,bert):
    cache={}
    def save_x(layer,x):
        if layer==1:cache['X']=x.copy()
    def collect(layer,P,V,Q,K):
        if layer!=1:return
        w=bundle[0]
        W=w[PREF+'output.dense.weight'].T
        Y=V@W.reshape(4,64,-1)
        bias=w[PREF+'output.dense.bias']
        D=(P@Y).sum(1)+bias
        cache.update(P=P,V=V,Q=Q,K=K,Y=Y,D=D,W=W,bias=bias)
    bert.encode(bundle,ids,collect,inspect_input=save_x)
    return cache

def factors(q,k,d):
    # Generalize fitted.init's whitened teacher-logit approximation to width d.
    def roots(x):
        x=x.reshape(-1,64)
        s,U=np.linalg.eigh(x.T@x/len(x))
        good=s>s.max()*1e-12
        s,U=np.sqrt(s[good]),U[:,good]
        return (U*s)@U.T,(U/s)@U.T
    C,Ci=roots(q)
    H,Hi=roots(k-k.mean(1,keepdims=True))
    u,s,vt=np.linalg.svd(C@H)
    scale=np.sqrt(s[:d]*np.sqrt(d)/8)
    return np.stack([(Ci@u[:,:d]*scale).T,(Hi@vt[:d].T*scale).T])

def loss_grad(coef,q,k,p,y):
    a,b=coef.reshape(2,-1,64)
    scale=np.sqrt(len(a))
    u,v=q@a.T,k@b.T
    T=softmax((u@v.transpose(0,2,1))/scale,axis=-1)
    err=(T-p)@y
    g=2*(err@y.transpose(0,2,1))
    z=(g-(g*T).sum(axis=-1,keepdims=True))*T/scale
    dA=((z@v).transpose(0,2,1)@q).sum(0)
    dB=((z.transpose(0,2,1)@u).transpose(0,2,1)@k).sum(0)
    return np.sum(err**2),np.stack([dA,dB]).ravel()

def check_gradient(x,args):
    small=tuple(a[[0,32,64]] for a in args)
    rng=np.random.default_rng(937)
    _,g=loss_grad(x,*small)
    for _ in range(5):
        delta=rng.normal(size=x.shape)
        delta/=np.linalg.norm(delta)
        h=1e-5
        fd=(loss_grad(x+h*delta,*small)[0]-loss_grad(x-h*delta,*small)[0])/(2*h)
        np.testing.assert_allclose(fd,g@delta,atol=2e-8,rtol=2e-6)

def train_one(bundle,train,head,d,start,fitted):
    h=head-1
    q,k=train['Q'][:,h],train['K'][:,h]
    y=train['Y'][:,h]/np.linalg.norm(train['D'],axis=(1,2),keepdims=True)
    args=q,k,train['P'][:,h],y
    if start=='paired':
        assert d==4
        x0=fitted.init(q,k)/np.sqrt(2.)
        u,v=q@x0[0].T,k@x0[1].T
        a,b=fitted.init(q,k)
        logits=np.einsum('bic,bjc->bij',q@a.T,k@b.T)/4
        np.testing.assert_allclose(u@v.transpose(0,2,1)/2,logits,atol=1e-10,rtol=1e-10)
    else:
        x0=factors(q,k,d)
    x0=x0.ravel()
    check_gradient(x0,args)
    fit=minimize(loss_grad,x0,args=args,method='L-BFGS-B',jac=True,
                 options={'maxiter':150,'maxcor':8})
    assert fit.nit==150 or fit.success,fit.message
    folded={}
    for name,M in zip(('query','key'),fit.x.reshape(2,d,64)):
        w=bundle[0]
        sl=slice(64*h,64*(h+1))
        key=PREF+'self.'+name
        folded[name]=w[key+'.weight'][sl].T@M.T
        folded[name+'_bias']=w[key+'.bias'][sl]@M.T
        proj=train['X']@folded[name]+folded[name+'_bias']
        np.testing.assert_allclose(proj,train[name[0].upper()][:,h]@M.T,rtol=0,atol=2e-11)
    return folded,dict(nit=int(fit.nit),nfev=int(fit.nfev),sse=float(fit.fun),
                       message=str(fit.message),initial_sse=float(loss_grad(x0,*args)[0]))

def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--paper',type=Path,default=HERE.parent,help='Path to the v0.1.0 paper directory (default: anc/)')
    ap.add_argument('--inputs',type=Path,required=True,help='Path to the six local BERT Mini and book files')
    ap.add_argument('--refit',type=Path,help='Train and write into a NEW directory, otherwise verify frozen weights')
    ap.add_argument('--weights',type=Path,default=HERE/'results')
    opts=ap.parse_args()
    paper=opts.paper.resolve()
    sys.path.insert(0,str(paper))
    import fitted,bert_data as bert,fetch
    bert.PATH=opts.inputs.resolve()
    for f in ('mini.safetensors','mini.json','vocab.txt','11.txt','1342.txt','1661.txt'):
        assert hashlib.sha256((bert.PATH/f).read_bytes()).hexdigest()==fetch.items[f][1],f
    bundle=bert.load('mini')
    ids=bert.inputs(64,104).reshape(3,104,64)
    tr=ids[:,:32].reshape(-1,64)
    te=ids[:,80:104].reshape(-1,64)
    assert len(tr)==96 and len(te)==72 and len(set(map(tuple,tr))&set(map(tuple,te)))==0
    folder=opts.refit or opts.weights
    if opts.refit:
        folder.mkdir(parents=True,exist_ok=False)
        train=make_batch(bundle,tr,bert)
        log={'numpy':np.__version__,'scipy':scipy.__version__,'runs':{}}
        for head,d,start in CASES:
            key=f'h{head}_d{d}_{start}'
            weights,info=train_one(bundle,train,head,d,start,fitted)
            print('Train',key,info,flush=True)
            log['runs'][key]=info
            np.savez(folder/(key+'.npz'),**weights)
        (folder/'train.json').write_text(json.dumps(log,indent=2)+'\n')
        del train
    test=make_batch(bundle,te,bert)
    X,P,V,Y,D,W,bias=[test[z] for z in ('X','P','V','Y','D','W','bias')]
    def full_output(tables):
        return (tables@V).transpose(0,2,1,3).reshape(72,64,256)@W+bias
    base=full_output(P)
    np.testing.assert_allclose(base,D,rtol=0,atol=2e-12)
    rows=[]
    def report(head,label,T):
        h=head-1
        np.testing.assert_allclose(T.sum(-1),1.,rtol=0,atol=1e-14)
        arr=fitted.metrics(P[:,h],Y[:,h],D,T)
        alt=P.copy()
        alt[:,h]=T
        direct=np.linalg.norm(base-full_output(alt),axis=(1,2))/np.linalg.norm(base,axis=(1,2))
        np.testing.assert_allclose(arr[:,0],direct,rtol=0,atol=1e-12)
        for i,(err,tv) in enumerate(arr):
            rows.append([head,label,BOOKS[i//24],81+i%24,err,tv])
        errs,tvs=arr.T
        print(head,label,'err min/mean/max',errs.min(),errs.mean(),errs.max(),
              'above20',int(sum(errs>.20)),'TV',tvs.mean(),flush=True)
        return arr
    with np.load(paper/'results/fitted.npz',allow_pickle=False) as f:
        scalar=report(4,'mixture4',fitted.replace(X,f))
    reference=np.loadtxt(paper/'results/fitted.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(reference[:,:2],np.array([r[2:4] for r in rows]),atol=0,rtol=0)
    np.testing.assert_allclose(reference[:,2:],scalar,atol=1e-9,rtol=0)
    for head in range(1,5):
        report(head,'uniform',np.full_like(P[:,0],1/64))
    for head,d,start in CASES:
        with np.load(folder/f'h{head}_d{d}_{start}.npz',allow_pickle=False) as w:
            q=X@w['query']+w['query_bias']
            k=X@w['key']+w['key_bias']
        assert q.shape==k.shape==(72,64,d)
        T=softmax((q@k.transpose(0,2,1))/np.sqrt(d),axis=2)
        report(head,f'd{d}_{start}',T)
    csvfile=folder/'windows.csv'
    if opts.refit:
        with csvfile.open('w',newline='') as f:
            out=csv.writer(f)
            out.writerow(['head','model','book','window','relative','tv'])
            out.writerows(rows)
    else:
        with csvfile.open() as f:old=list(csv.reader(f))[1:]
        assert len(rows)==len(old)
        for r,b in zip(rows,old):
            assert list(map(str,r[:4]))==b[:4]
            np.testing.assert_allclose(r[4:],np.array(b[4:],float),atol=1e-9,rtol=0)
        print('PASS: frozen controls, full output, and archived mixture.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    run()
