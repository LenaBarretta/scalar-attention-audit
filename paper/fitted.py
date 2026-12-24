"""One fixed replacement of Mini layer 2 head 4. Full input, fixed values.
Fit on windows 1-32 if requested, otherwise use the archived affine projections.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from native import FIRST,LAST,BOOKS,COUNT,DIR

def replace(X,weights):
    """X is a batch of hidden states entering layer 2, [B,n,256].
    Returns the replacement routing, [B,n,n], without original Q or K.
    """
    q=X@weights['query']+weights['query_bias']
    k=X@weights['key']+weights['key_bias']
    A=q.transpose(0,2,1)[:,:,:,None]*k.transpose(0,2,1)[:,:,None,:]
    Z=np.exp(A-A.max(axis=-1,keepdims=True))
    return (Z/Z.sum(axis=-1,keepdims=True)).mean(1)

def init(q,k):
    # A rank-one fit for independent draws from Q and within-window centered K.
    def roots(Y):
        Y=Y.reshape(-1,Y.shape[-1])
        e,U=np.linalg.eigh(Y.T@Y/len(Y))
        keep=e>e.max()*1e-12
        U=U[:,keep];s=np.sqrt(e[keep])
        return (U*s)@U.T,(U/s)@U.T
    C,Ci=roots(q);D,Di=roots(k-k.mean(1,keepdims=True))
    u,s,vt=np.linalg.svd(C@D)
    scale=np.sqrt(s[0]/np.sqrt(q.shape[-1]))
    base=np.stack([Ci@u[:,0]*scale,Di@vt[0]*scale])
    return base[:,None,:]+np.random.RandomState(129).randn(2,4,64)*.015

def objective(coef,q,k,p,y):
    from scipy.special import softmax
    a,b=coef.reshape(2,4,64)
    u=(q@a.T).transpose(0,2,1)
    v=(k@b.T).transpose(0,2,1)
    probs=softmax(u[:,:,:,None]*v[:,:,None,:],axis=-1)
    err=(probs.mean(1)-p)@y
    grad=.5*(err@y.swapaxes(-2,-1))[:,None]
    z=probs*(grad-np.sum(grad*probs,axis=-1,keepdims=True))
    gu=(z@v[...,None])[...,0]
    gv=(z.swapaxes(-2,-1)@u[...,None])[...,0]
    return np.sum(np.sum(err**2,axis=(1,2))),np.stack([(gu@q).sum(0),(gv@k).sum(0)]).ravel()

def fold(bundle,coef):
    out={}
    for kind,A in zip(('query','key'),coef.reshape(2,4,64)):
        pref='bert.encoder.layer.1.attention.self.'+kind
        out[kind]=bundle[0][pref+'.weight'][192:].T@A.T
        out[kind+'_bias']=bundle[0][pref+'.bias'][192:]@A.T
    return out

def metrics(P,Y,D,T):
    err=np.linalg.norm((P-T)@Y,axis=(1,2))/np.linalg.norm(D,axis=(1,2))
    tv=np.abs(P-T).sum((1,2))/(2*P.shape[1])
    return np.stack([err,tv],axis=1)

def run(inputs,train=False,save=None):
    import bert_data as bert
    from scipy.optimize import minimize
    bert.PATH=inputs
    bundle=bert.load('mini')
    ids=bert.inputs(64,LAST).reshape(3,LAST,64)
    coef={}
    def keep(l,x):
        if l==1:coef['X']=x
    def visit(l,P,V,Q,K):
        if l!=1:return
        name='bert.encoder.layer.1.attention.output.dense.'
        W=bundle[0][name+'weight'].T
        Y=V@W.reshape(4,64,-1)
        D=(P@Y).sum(1)+bundle[0][name+'bias']
        if 'weights' not in coef:
            q,k=Q[:,3],K[:,3]
            y=Y[:,3]/np.linalg.norm(D,axis=(1,2),keepdims=True)
            result=minimize(objective,init(q,k).ravel(),args=(q,k,P[:,3],y),
                    method='L-BFGS-B',jac=True,options={'maxiter':150,'maxcor':8})
            print('Fit iterations',result.nit,'loss',result.fun)
            coef['weights']=fold(bundle,result.x)
        T=replace(coef['X'],coef['weights'])
        coef['scores']=metrics(P[:,3],Y[:,3],D,T)
    if train:
        bert.encode(bundle,ids[:,:32].reshape(-1,64),visit,inspect_input=keep)
    else:
        with np.load(DIR/'results'/'fitted.npz',allow_pickle=False) as z:coef['weights']=dict(z)
    bert.encode(bundle,ids[:,FIRST-1:].reshape(-1,64),visit,inspect_input=keep)
    z=coef['scores']
    print('Mini 2 4, relative and TV, mean',z.mean(0),'min',z.min(0),'max',z.max(0),
          'within 20% relative',int((z[:,0]<=.2).sum()))
    if save:
        save.mkdir(parents=True,exist_ok=False)
        np.savez(save/'fitted.npz',**coef['weights'])
        with (save/'fitted.csv').open('w',newline='') as f:
            out=csv.writer(f)
            out.writerow(['book','window','relative','tv'])
            for i,row in enumerate(z):out.writerow([BOOKS[i//COUNT],FIRST+i%COUNT,*row])
    if not train:
        ref=np.loadtxt(DIR/'results'/'fitted.csv',delimiter=',',skiprows=1)
        np.testing.assert_allclose(z,ref[:,2:],rtol=0,atol=1e-9)
        print('PASS: 72 archived fitted replacements.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=DIR/'test')
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    run(args.inputs,args.refit,args.out)
