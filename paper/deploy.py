"""Evaluate the packed attention sublayer of Mini layer 2 before the residual."""
from pathlib import Path
import argparse
import bert_data as bert
import numpy as np
from scipy.special import softmax
kit=Path(__file__).resolve().parent

def compile_dense(bundle,weights):
    """Return the standalone pre-residual dense sublayer for Mini layer 2."""
    w=bundle[0]; p='bert.encoder.layer.1.attention.'
    params={}
    for kind in ('query','key'):
        src=p+'self.'+kind
        params[kind]=(np.concatenate([w[src+'.weight'][:192].T,weights[kind]],axis=1),
                      np.concatenate([w[src+'.bias'][:192],weights[kind+'_bias']]))
    for kind in ('self.value','output.dense'):
        params[kind]=(w[p+kind+'.weight'].T.copy(),w[p+kind+'.bias'].copy())
    return params

def dense(X,params):
    """Compute the complete dense output using packed 196-dimensional Q,K."""
    def linear(X,k):
        w,b=params[k]
        return X@w+b
    q,k,v=[linear(X,z) for z in ('query','key','self.value')]
    B,n=X.shape[:2]
    def heads(x,h):
        return x.reshape(B,n,h,64).transpose(0,2,1,3)
    qm,km=heads(q[:,:,:192],3),heads(k[:,:,:192],3)
    A=softmax(qm@km.swapaxes(-1,-2)/8,axis=-1)
    qs,ks=q[:,:,192:].transpose(0,2,1),k[:,:,192:].transpose(0,2,1)
    S=softmax(qs[:,:,:,None]*ks[:,:,None,:],axis=-1).mean(axis=1,keepdims=True)
    V=heads(v,4)
    result=(np.concatenate([A,S],axis=1)@V).transpose(0,2,1,3).reshape(B,n,256)
    return linear(result,'output.dense')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,default=kit/'test')
    bert.PATH=ap.parse_args().inputs
    ids=bert.inputs(64,104).reshape(3,104,64)[:,80:].reshape(-1,64)
    bundle=bert.load('mini')
    with np.load(kit/'results/fitted.npz',allow_pickle=False) as saved:packed=compile_dense(bundle,saved)
    print('deployed attention parameters with biases',sum(v.size for pair in packed.values() for v in pair))
    assert sum(v.size for pair in packed.values() for v in pair)==232328
    X={}
    def keep(l,x):
        if l==1:X[l]=x.copy()
    def assess(l,P,V,Q,K):
        if l!=1:return
        B,n=P.shape[0],P.shape[2]
        A=(P@V).transpose(0,2,1,3).reshape(B,n,256)
        p='bert.encoder.layer.1.attention.output.dense.'
        D=A@bundle[0][p+'weight'].T+bundle[0][p+'bias']
        output=dense(X[l],packed)
        err=np.linalg.norm(D-output,axis=(1,2))/np.linalg.norm(D,axis=(1,2))
        ref=np.loadtxt(kit/'results/fitted.csv',delimiter=',',skiprows=1)
        print('max disagreement',np.max(abs(err-ref[:,2])))
        assert np.max(abs(err-ref[:,2]))<=1e-12
    bert.encode(bundle,ids,assess,inspect_input=keep)
