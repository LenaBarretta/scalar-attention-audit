"""Test scalar replacement on a fixed input. NumPy only.
Use pre-dropout probabilities on fully visible keys. Each replacement has
scalar product scores without extra biases, arbitrary finite scalar parameters
and convex mixing weights shared across rows. All values are kept fixed.
"""
from pathlib import Path
import argparse
import numpy as np
from routing_audit import _check, capacities

def distance(P):
    """Mean row TV distance to the harmonic relaxation, also for batched inputs."""
    P=_check(P)
    n,m=P.shape[-2:]
    a=np.sort(P,axis=-2)[...,::-1,:]
    excess=np.sort(a,axis=-1)[...,::-1].cumsum(-1)-capacities(m)
    return excess.max(-1).clip(min=0).sum(-1)/n

def _array(X,shape):
    if np.iscomplexobj(X):raise ValueError('Expected real arrays')
    X=np.asarray(X,dtype=float)
    if X.shape!=shape or not np.isfinite(X).all():raise ValueError(f'Expected finite array of shape {shape}')
    return X

def direction(P,V):
    """Return a ridge direction."""
    W=V-V.mean(0)
    G=W@W.T
    reg=np.trace(G)/len(G)
    if reg==0:return np.zeros((len(P),V.shape[1]))
    U=(P-P.mean(0))@np.linalg.solve(G+reg*np.eye(len(G)),W)
    return U

def lower(P,V,D,U,others=(),rank=8):
    """Relative Frobenius lower bound. Each additional pair (P2,V2) may
    change its routing arbitrarily within the row simplex. U can be any test matrix.
    """
    denom=np.linalg.norm(U)*np.linalg.norm(D)
    if not np.isfinite(denom):raise ValueError('Nonfinite norm')
    if denom==0:return 0.
    A=U@V.T
    C=A-np.sort(A,axis=1)[:,[-min(rank,A.shape[1])]]
    c=np.sort(C.clip(min=0).sum(0))[::-1]
    num=np.sum(P*C)-np.sum(c/np.ceil(np.arange(1,len(c)+1)/2))
    for R,W in others:
        B=U@W.T
        num-=np.sum(B.max(1))-np.sum(B*R)
    return max(0.,float(num/denom))

def probe(P,V=None,D=None,head=0,return_witness=False):
    """P is [n,m] or [H,n,m]. V is [m,d] or [H,m,d] after any fixed projection.
    D is the [n,d] reference output for the denominator, by default sum_h P_h V_h.
    """
    P=_check(P)
    if P.ndim==2:P=P[None]
    if P.ndim!=3:raise ValueError('Expected one table or a stack of heads')
    H,n,m=P.shape
    if not 0<=head<H:raise ValueError('Invalid head index')
    R=P[head]
    out=dict(maxima_tv=float(distance_one(R)),layered_tv=float(distance(R)),
             uniform_tv=float(np.abs(R-1/m).sum()/(2*n)))
    if V is None:
        if D is not None:raise ValueError('Provide V with D')
        return out
    V=np.asarray(V)
    if V.ndim==2:V=V[None]
    if V.ndim!=3 or not V.shape[-1]:raise ValueError('Invalid V dimensions')
    d=V.shape[-1]
    V=_array(V,(H,m,d))
    D=_array(D if D is not None else (P@V).sum(0),(n,d))
    if np.linalg.norm(D)==0:raise ValueError('Relative error undefined for zero reference output')
    Y=V[head]
    U=direction(R,Y)
    out['single_lower']=lower(R,Y,D,U)
    out['uniform_relative']=float(np.linalg.norm((R-1/m)@Y)/np.linalg.norm(D))
    if H>1:
        js=[g for g in range(H) if g!=head]
        X=V-V.mean(1,keepdims=True)
        Z=X[js].reshape(-1,d)
        G=X[head].T@X[head]
        lam=np.trace(G)/m
        if lam>0:
            M=G+lam*np.eye(d)+m*(Z.T@Z)
            J=(R-R.mean(0))@np.linalg.solve(M,X[head].T).T
        else:J=np.zeros_like(U)
        other=[(P[g],V[g]) for g in js]
        out['joint_lower']=lower(R,Y,D,J,other)
        if return_witness:out['J']=J
    if return_witness:out['U']=U
    if not np.isfinite(list(v for k,v in out.items() if k not in ('J','U'))).all():
        raise ValueError('Nonfinite arithmetic')
    return out

def distance_one(R):
    excess=np.sort(R.max(0))[::-1].cumsum()-capacities(R.shape[1])
    return max(0.,float(excess.max()/len(R)))

def verdict(lo,hi,tol):
    if lo>tol+1e-9:return 'ruled out by lower bound'
    if hi<tol-1e-9:return 'uniform routing fits'
    return 'unresolved'

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('file',type=Path,help='.npy for P alone, or .npz with P and optional V and D')
    a.add_argument('--head',type=int,default=1,help='one-based head index')
    a.add_argument('--tv',type=float,default=.05)
    a.add_argument('--relative',type=float,default=.10)
    args=a.parse_args()
    if not (0<=args.tv<=1 and 0<=args.relative<np.inf):a.error('Invalid tolerances')
    data=np.load(args.file,allow_pickle=False)
    if isinstance(data,np.ndarray):data={'P':data}
    out=probe(data['P'],data.get('V'),data.get('D'),args.head-1)
    print('Numerical bounds. Check borderline cases at higher precision.')
    for k,v in out.items():print(f'{k:20s} {v:.9f}')
    print('Mean row TV:',verdict(out['layered_tv'],out['uniform_tv'],args.tv))
    for k in ('single_lower','joint_lower'):
        if k in out:print('Relative output ('+k.split('_')[0]+'):',verdict(out[k],out['uniform_relative'],args.relative))
