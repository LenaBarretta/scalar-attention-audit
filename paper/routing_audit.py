"""Necessary conditions for attention distillation. No training is needed.
Input: array [...,queries,keys] of nonnegative row-stochastic probabilities.
Requires a common, completely visible key set and no pair-dependent logit bias
in the replacement. Sums of heads have nonnegative row-shared weights summing to 1.
Rows within 1e-6 of unit mass are renormalized before evaluation.
All KL outputs use natural logarithms. Bounds are numerical evaluations of
analytic inequalities. Recheck borderline cases at higher precision.
"""
import numpy as np

def _check(p):
    if np.iscomplexobj(p):raise ValueError('Complex probabilities are not supported')
    p=np.asarray(p,dtype=float)
    if p.ndim<2 or min(p.shape[-2:])<1 or not np.isfinite(p).all() or p.min()<0:
        raise ValueError('Expected a finite nonnegative array [..., queries, keys]')
    if np.max(abs(p.sum(-1)-1))>1e-6:
        raise ValueError('Rows must sum to 1. Use pre-dropout probabilities.')
    return p/p.sum(-1,keepdims=True)

def capacities(n):
    return np.cumsum(1.0/np.ceil(np.arange(1,n+1)/2))

def scalar_bounds(p):
    """Per matrix lower bounds for any convex mixture of scalar dot-product heads.
    mean_tv and max_tv are over rows. mean_kl is KL(teacher || replacement)
    averaged over rows. m_at_mean_tv is a witness size, 0 if inconclusive.
    """
    p=_check(p)
    nq,nk=p.shape[-2:]
    s=np.sort(p.max(-2),axis=-1)[...,::-1].cumsum(-1)
    cap=capacities(nk)
    excess=np.maximum(s-cap,0)
    a=np.clip(s/nq,0,1)
    b=np.minimum(cap/nq,1)
    # Binary data processing for an event that one selected row receives each column.
    kl=np.zeros_like(s)
    u=(a>b)&(b<1)
    x=a[u]; y=np.broadcast_to(b,s.shape)[u]
    kl[u]=x*np.log(x/y)+(1-x)*np.log(np.maximum(1-x,1e-300)/(1-y))
    return dict(mean_tv=excess.max(-1)/nq,
                max_tv=(excess/np.minimum(nq,np.arange(1,nk+1))).max(-1),
                mean_kl=np.maximum(0,kl.max(-1)),total_sensitivity=s[...,-1],
                m_at_mean_tv=np.where(excess.max(-1)>0,1+excess.argmax(-1),0))

def four_token_cut(p):
    """Full visibility. Tied scalar mixture. Indices 1,2,3,4 in paper order.
    Positive returned value certifies exclusion. No statement if <= 0.
    """
    p=_check(p)
    if p.shape[-2:]!=(4,4):raise ValueError("Expected [...,4,4]")
    d=p[...,2,2]-p[...,2,1]
    return d-(.074+2*(1-p[...,0,0])+2*p[...,1,0]+p[...,2,0]+2*(1-p[...,3,3]))


