"""Contiguous four-token blocks of the teacher value Gram matrix.
Both teacher and hypothetical student normalize WITHIN each block,
before mixing heads. This is a distinct, local distillation task.
"""
import os, csv
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.special import softmax
from pathlib import Path
from bert_data import inputs,load,encode,BOOKS
from routing_audit import scalar_bounds
OUT=Path(__file__).resolve().parent/'results'
COUNT=32
LENGTH=64
NCAL=8
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

from routing_audit import four_token_cut
import itertools

def run(name,windows):
    rows=[]
    def visit(l,P,V,Q,K):
        # Exclude special tokens. 15 disjoint blocks, two unused wordpieces.
        vec=V[:,:,1:61,:].reshape(len(V),V.shape[1],15,4,64)
        rel=softmax(vec@vec.swapaxes(-1,-2)/8,axis=-1)
        for h in range(V.shape[1]):
            R=rel[:,h]
            base=scalar_bounds(R)
            perm=list(itertools.permutations(range(4)))
            allcuts=np.stack([four_token_cut(R[...,a,:][...,:,a]) for a in perm])
            winner=allcuts.argmax(0)
            for i in range(len(R)):
                for u in range(15):
                    j=winner[i,u]
                    rows.append(dict(model=name,layer=l+1,head=h+1,
                        book=list(BOOKS)[i//24],window=9+i%24,block=u+1,
                        order=''.join(str(t+1) for t in perm[j]),margin=allcuts[j,i,u],
                        mean_tv_lb=base['mean_tv'][i,u],trace=R[i,u].trace(),
                        matrix=' '.join(map(str,R[i,u].ravel()))))
    encode(load(name),windows,visit)
    for group in ('all','last'):
        last=max(r['layer'] for r in rows)
        z=[r for r in rows if (group=='all' or r['layer']==last)]
        only=[r for r in z if r['margin']>1e-7 and r['mean_tv_lb']<1e-13]
        print(name,group,len(z),sum(r['margin']>1e-7 for r in z),
              sum(r['mean_tv_lb']>1e-7 for r in z),len(only))
        if only:print(max(only,key=lambda r:r['margin']))
    write(name+'_blocks.csv',rows)

if __name__=='__main__':
    windows=inputs(LENGTH,COUNT).reshape(3,COUNT,LENGTH)[:,NCAL:].reshape(-1,LENGTH)
    for m in ('tiny','mini'):run(m,windows)
