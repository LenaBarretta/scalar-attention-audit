"""Independent numerical controls. Not used in any proof."""
import itertools
import numpy as np
from scipy.special import softmax
from scipy.optimize import linprog
from hull import distance
from ordered import violations
from local_hull import dictionary

def test():
    rng=np.random.default_rng(23122026)
    checked=0
    for m in range(2,8):
        for n in [2,8,27]:
            for _ in range(50):
                key=np.sort(rng.normal(size=(5,1,m)),-1)
                q=rng.normal(size=(5,n,1))*10**rng.uniform(-1,3)
                p=softmax(q*key,axis=-1)
                matrix=np.einsum('a,aij->ij',rng.dirichlet(np.ones(5)),p)
                assert max(violations(matrix,range(m)))<=5e-12
                checked+=1
    # Test that eight prescribed keys can violate the two-chain criterion.
    m=8
    K=np.array([0]+[.5]*(m-2)+[1])
    q=2*np.log(1+np.sqrt(m))*np.array([[-1],[1]])
    X=softmax(q*K,axis=-1)
    assert abs(violations(X,range(m))[1]-(2*(m-1)/(m+2*np.sqrt(m))-1))<1e-10
    # A full dictionary formulation with no common-cut LP variables.
    A=np.array(sorted(dictionary()),dtype=float).T/12
    mat=np.c_[A,np.eye(16),-np.eye(16)]
    E=np.r_[mat,np.array([[1.]*A.shape[1]+[0.]*32])]
    cost=np.r_[np.zeros(A.shape[1]),np.ones(32)/8]
    cases=[np.eye(4),np.ones((4,4))/4]
    cases+=[rng.dirichlet([.21]*4,4) for _ in range(20)]
    for P in cases:
        d,closest=distance(P)
        ref=linprog(cost,A_eq=E,b_eq=np.r_[P.ravel(),1.],bounds=(0,None),method='highs')
        assert ref.success and abs(ref.fun-d)<1e-7
        assert abs(np.abs(closest-P).sum()/8-d)<1e-7
        assert np.min(closest)>-1e-8 and np.max(abs(closest.sum(axis=1)-1))<1e-8
    assert abs(distance(np.eye(4))[0]-.25)<1e-9
    assert abs(distance(np.eye(4),True)[0]-.25)<1e-9
    print('PASS:',checked,'ordered mixtures, eight-key violation,',len(cases),'paired TV LPs.')
if __name__=='__main__':test()
