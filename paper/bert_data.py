"""Offline NumPy inference for two specific public uncased BERT checkpoints.
Reads only named float32 tensors (no pickle or model code). Evaluation mode.
"""
from pathlib import Path
import numpy as np
from scipy.special import erf, softmax
import json, unicodedata as ud
BOOKS = {11: "Alice was beginning", 1342: "It is a truth universally acknowledged",
         1661: "To Sherlock Holmes she is always"}
PATH = Path(__file__).resolve().parent/"test"

def vocab():
    return {w:i for i,w in enumerate((PATH/'vocab.txt').read_text().splitlines())}

def tokenize(text, v):
    # Basic uncased normalization for these three English excerpts, then WordPiece.
    pieces=[]
    for c in text:
        if c.isspace(): pieces.append(' '); continue
        if ud.category(c)[0]=='C' or c=='\ufffd': continue
        o=ord(c)
        if ud.category(c)[0]=='P' or 33<=o<=47 or 58<=o<=64 or 91<=o<=96 or 123<=o<=126:
            pieces.extend((' ',c,' '))
        else: pieces.append(c)
    text=''.join(c for c in ud.normalize('NFD',''.join(pieces).lower()) if ud.category(c)!='Mn')
    out=[]
    for w in text.split():
        sub=[]; j=0
        while j<len(w):
            for k in range(len(w),j,-1):
                s=('##' if j else '')+w[j:k]
                if s in v: break
            else:
                sub=[v['[UNK]']];break
            sub.append(v[s]); j=k
        out.extend(sub)
    return out

def inputs(length=64, count=32):
    out=[];v=vocab()
    for n,start in BOOKS.items():
        t=(PATH/f'{n}.txt').read_text(encoding='utf-8-sig')
        a=t.index(start)
        tokens=tokenize(t[a:a+max(40000,length*count*10)],v)
        assert len(tokens)>=(length-2)*count
        for j in range(count):
            out.append([v['[CLS]']]+tokens[j*(length-2):(j+1)*(length-2)]+[v['[SEP]']])
    return np.array(out,dtype=int)

def load(model):
    f=PATH/('model.safetensors' if model=='tiny' else 'mini.safetensors')
    with f.open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little')
        if size>1_000_000: raise ValueError("Unexpected header")
        h=json.loads(stream.read(size))
    result={}
    for name,t in h.items():
        if t.get("dtype")!="F32":continue
        start,end=t["data_offsets"]
        if end-start!=4*np.prod(t['shape']): raise ValueError("Unexpected dimensions")
        result[name]=np.memmap(f,dtype='<f4',mode='r',offset=start+size+8,shape=tuple(t['shape']))
    return result,json.loads((PATH/(model+'.json')).read_text())

def gelu(x):
    return x*0.5*(1+erf(x/np.sqrt(2.0)))

def encode(bundle,ids,apply=None,inspect_input=None):
    w,config=bundle
    n,d,h=ids.shape[-1],config['hidden_size'],config['num_attention_heads']
    def linear(x,name):
        return x@w[name+'.weight'].T+w[name+'.bias']
    def ln(x,name):
        z=x-x.mean(axis=-1,keepdims=True)
        return z/np.sqrt((z*z).mean(axis=-1,keepdims=True)+config['layer_norm_eps'])*w[name+'.weight']+w[name+'.bias']
    prefix='bert.embeddings.'
    X=w[prefix+'word_embeddings.weight'][ids].astype('float64')
    X+=w[prefix+'token_type_embeddings.weight'][0]
    X+=w[prefix+'position_embeddings.weight'][:n]
    X=ln(X,prefix+'LayerNorm')
    for l in range(config['num_hidden_layers']):
        if inspect_input is not None:inspect_input(l,X)
        p=f'bert.encoder.layer.{l}.'
        q,k,v=(linear(X,p+'attention.self.'+a) for a in ('query','key','value'))
        v=v.reshape(len(ids),n,h,d//h).transpose(0,2,1,3)
        q=q.reshape(len(ids),n,h,d//h).transpose(0,2,1,3)
        k=k.reshape(len(ids),n,h,d//h).transpose(0,2,1,3)
        P=softmax((q@k.swapaxes(-1,-2))/np.sqrt(d//h),axis=-1)
        if apply is not None:
            alt=apply(l,P,v,q,k)
            if alt is not None: P=alt
        z=(P@v).transpose(0,2,1,3).reshape(len(ids),n,d)
        X=ln(X+linear(z,p+'attention.output.dense'),p+'attention.output.LayerNorm')
        X=ln(X+linear(gelu(linear(X,p+'intermediate.dense')),p+'output.dense'),p+'output.LayerNorm')
    return X
