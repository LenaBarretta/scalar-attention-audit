"""Distance to scalar softmax mixtures with full visibility, in mean row TV.
Usage: python3 hull.py example.npy [--ordered]
The LP is numerical. Use verify_all.py for rational proofs on stored targets.
"""
import itertools, argparse
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from ordered import violations

def distance(P,ordered=False):
    """P is a 2D stochastic matrix. Free-order LP grows factorially in m.
    --ordered fixes the displayed order, including its reversal.
    """
    P=np.asarray(P,dtype=float)
    if P.ndim!=2 or not np.isfinite(P).all() or min(P.shape)<1 or np.min(P)<0 or np.max(abs(P.sum(1)-1))>1e-7:
        raise ValueError('Expected a finite nonnegative row-stochastic matrix')
    P=P/P.sum(1,keepdims=True)
    n,m=P.shape
    if m==1:return 0.,P
    if ordered and m>=8:raise ValueError('For ordered m >= 8 this LP only gives an inner approximation.')
    if ordered and max(violations(P,list(range(m))))<=0:return 0.,P
    # For each order and cut, allocate a shared mass; within it, each
    # row independently distributes that mass over the m allowed supports.
    # Uniform full rows are redundant: combine the two entire cut parts.
    orders=[tuple(range(m))] if ordered else (o for o in itertools.permutations(range(m)) if o[0]<o[-1])
    rows=[];cols=[];vals=[];rhs=[1.]+list(P.ravel())
    def add(i,j,v):
        rows.append(i);cols.append(j);vals.append(v)
    # The first 2*n*m nonnegative variables are residuals of either sign.
    for i in range(n*m):
        add(i+1,i,1.);add(i+1,n*m+i,-1.)
    q=2*n*m
    for o in orders:
        for h in range(1,m):
            ix=q;add(0,q,1.);q+=1
            supports=[o[:j] for j in range(1,h+1)]+[o[j:] for j in range(h,m)]
            for i in range(n):
                a=len(rhs);rhs.append(0.);add(a,ix,-1.)
                for S in supports:
                    add(a,q,1.)
                    for j in S:add(1+i*m+j,q,1./len(S))
                    q+=1
    A=coo_matrix((vals,(rows,cols)),shape=(len(rhs),q)).tocsc()
    c=np.zeros(q);c[:2*n*m]=1/(2*n)
    ans=linprog(c,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not ans.success:raise ArithmeticError(ans.message)
    Q=P-ans.x[:n*m].reshape(n,m)+ans.x[n*m:2*n*m].reshape(n,m)
    return float(ans.fun),Q

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path')
    p.add_argument('--ordered',action='store_true')
    p.add_argument('--save',help='Output path for closest matrix as .npy')
    args=p.parse_args()
    P=np.load(args.path,allow_pickle=False)
    if P.ndim==2 and not args.ordered and P.shape[1]>6:
        p.error('Free-order LP grows factorially. For m>6 call distance() directly after checking memory.')
    d,Q=distance(P,args.ordered)
    print('Numerical mean TV distance to the closed hull:',d)
    if args.save:np.save(args.save,Q)

