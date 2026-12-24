"""Cross-check the sorting formula against an independent LP on small tables."""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from screen import distance,probe
from native_check import verify_tv
from hull import distance as hull_distance
from native import DIR,read
from fitted import objective

def direct_lp(R):
    n,m=R.shape
    # P_ij, z_j, positive parts t_ij, with P_ij <= z_j, R_ij - P_ij <= t_ij.
    I=np.eye(n*m)
    Z=np.zeros((n*m,m))
    M=np.block([[I,-np.tile(np.eye(m),(n,1)),np.zeros_like(I)],
                [-I,Z,-I]])
    b=np.r_[np.zeros(n*m),-R.ravel()]
    c=np.r_[np.zeros(n*m+m),np.ones(n*m)/n]
    sets=[];limits=[]
    for s in range(1,m+1):
        cap=sum(1/k for k in range(1,s//2+1))+sum(1/k for k in range(1,(s+1)//2+1))
        for S in combinations(range(m),s):
            row=np.zeros_like(c)
            row[n*m+np.array(S)]=1.
            sets.append(row);limits.append(cap)
    E=np.c_[np.kron(np.eye(n),np.ones((1,m))),np.zeros((n,m+n*m))]
    sol=linprog(c,A_ub=np.vstack([M,sets]),b_ub=np.r_[b,limits],A_eq=E,b_eq=np.ones(n),method='highs')
    assert sol.success
    return sol.fun

def tests():
    rng=np.random.default_rng(534)
    cases=0
    for n in (1,3,6,12):
        for m in (2,3,4,5,7):
            for alpha in (.03,.12,.4,1.5):
                p=rng.dirichlet([alpha]*m,n)
                val=distance(p)
                assert abs(direct_lp(p)-val)<1e-7
                assert abs(float(verify_tv(p.tolist()))-val)<1e-10
                cases+=1
    R=np.array([[1,0,0,0],[0,1,0,0],[0,0,.5,.5]])
    assert abs(distance(R))<1e-10 and abs(hull_distance(R)[0]-1/9)<1e-9
    for t in (1,2,9):
        R=np.repeat(np.eye(3),t,axis=0)
        assert abs(distance(R)-1/6)<1e-11
    P=np.eye(16)
    assert probe(P,np.ones((16,2)))['single_lower']==0
    # Permuting one teacher's routing to the other head permits exact cancellation.
    stats=probe(np.stack((P,np.ones_like(P)/16)),np.stack([P,P]))
    assert stats['single_lower']>.1 and stats['joint_lower']<1e-10
    for invalid in (np.zeros_like(P),P.astype(complex),P*np.nan,P-1,P*2):
        try:probe(invalid)
        except ValueError:continue
        raise AssertionError('Invalid input accepted')
    with np.load(DIR/'results'/'native.npz',allow_pickle=False) as s:
        a=probe(s['P'],s['V'],s['D'])
        assert a['single_lower']>.29 and a['joint_lower']>.218
    rows=dict(read(DIR/'results'/'native.csv'))
    assert len(rows)==1440
    top,tv,_,single,uniform,joint=np.array(list(rows.values())).T
    assert tuple((x>t).sum() for x,t in [(top,.05),(tv,.05),(single,.1),(joint,.1)])==(865,867,273,217)
    assert (np.maximum(single,joint)<=uniform+1e-8).all()
    assert min(x[4] for k,x in rows.items() if k[:3]==('mini',2,4))>.23
    # Directional derivative of the calibrated four-component loss.
    q,k=rng.normal(size=(2,3,8,64))
    a,d=rng.normal(size=(2,512))*.02
    data=[q,k,rng.dirichlet(np.ones(8),size=(3,8)),rng.normal(size=(3,8,12))]
    delta=1e-5
    fd=(objective(a+delta*d,*data)[0]-objective(a-delta*d,*data)[0])/(2*delta)
    assert abs(fd-objective(a,*data)[1]@d)<1e-7
    print('PASS:',cases,'harmonic LPs, strict gap, repeated labels, compensation, counts and fit gradient.')
if __name__=='__main__':tests()
