"""Optional independent inference check via Hugging Face Transformers, on local files only.
Usage: python3 reference_bert.py [input_directory]   (default: test)
"""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',USE_TF='0',USE_FLAX='0',
                  TOKENIZERS_PARALLELISM='false')
from pathlib import Path
import torch, transformers, numpy as np
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizer
import sys,json,csv, native
root=Path(__file__).resolve().parent
path=Path(sys.argv[1]) if len(sys.argv)>1 else root/'test'
torch.set_num_threads(1)
torch.set_grad_enabled(False)
print('Version',torch.__version__,transformers.__version__,np.__version__)
tok=BertTokenizer(vocab_file=str(path/'vocab.txt'),do_lower_case=True)
assert tok.vocab_size==30522
books={11:'Alice was beginning',1342:'It is a truth universally acknowledged',1661:'To Sherlock Holmes she is always'}
ids=[]
newids=[]
for n,start in books.items():
    t=(path/f'{n}.txt').read_text(encoding='utf-8-sig')
    t=t[t.index(start):][:60000]
    pieces=tok.convert_tokens_to_ids(tok.tokenize(t))
    for w in range(native.FIRST, native.LAST+1):
        newids.append(tok.build_inputs_with_special_tokens(pieces[62*(w-1):62*w]))
    for w in range(9,33):
        ids.append(tok.build_inputs_with_special_tokens(pieces[62*(w-1):62*w]))
ids=torch.tensor(ids)
newids=torch.tensor(newids)
assert newids.shape==(72,64)
assert ids.shape==(72,64)
def run(name):
    cfg=BertConfig.from_json_file(str(path/(name+'.json')))
    cfg._attn_implementation='eager'
    net=BertModel(cfg,add_pooling_layer=False)
    tensors=load_file(str(path/('model.safetensors' if name=='tiny' else 'mini.safetensors')))
    state={k:tensors['bert.'+k] for k in net.state_dict()}
    net.load_state_dict(state,strict=True)
    net=net.double().eval()
    H=cfg.num_attention_heads
    L=cfg.num_hidden_layers
    # Invoke the reference encoder. Extract value projections via output hooks.
    captured=[]
    for layer in net.encoder.layer:
        layer.attention.self.value.register_forward_hook(lambda module,args,v:captured.append(v.detach().clone()))
    net(ids,attention_mask=torch.ones_like(ids))
    assert len(captured)==L
    vec=torch.stack(captured)[:,:,1:61].reshape(L,72,15,4,H,64).permute(0,4,1,2,3,5)
    ref=(vec@vec.transpose(-2,-1)/8).softmax(-1).numpy()
    arr=np.zeros_like(ref)
    with (root/'results'/(name+'_blocks.csv')).open() as f:
        for r in csv.DictReader(f):
            lay,h,b,w,x=[int(r[k]) for k in ('layer','head','book','window','block')]
            arr[lay-1,h-1,24*list(books).index(b)+w-9,x-1]=np.array(r['matrix'].split(),float).reshape(4,4)
    assert arr.min()>0 and ref.shape==arr.shape
    err=abs(ref-arr)
    print(name,arr.size//16,'blocks, max entry difference',err.max(),'max row TV',err.sum(-1).max()/2)
    assert err.max()<1e-10
    if name=='mini':
        probe=json.loads((root/'results'/'features.json').read_text())
        sub=np.vstack([vec[l-1,h-1,24*list(books).index(b)+w-9,x-1].numpy()
                        for l,h,b,w,x in probe['case_order']])
        sub=sub[:,probe['columns_zero_based']]
        goal=np.array(probe['minor'],float)/int(probe['denominator'])
        print('Selected minor, max entry difference',abs(sub-goal).max())
        assert abs(sub-goal).max()<1e-10
    # Second set of windows. Use Hugging Face probabilities and the dense
    # output hook from the unmodified encoder in evaluation mode.
    captured.clear()
    dense=[]
    for layer in net.encoder.layer:
        layer.attention.output.dense.register_forward_hook(lambda mod,args,y:dense.append(y.detach().clone()))
    out=net(newids,attention_mask=torch.ones_like(newids),output_attentions=True,output_hidden_states=True)
    assert len(out.attentions)==len(dense)==len(captured)==L
    saved=dict(native.read(root/'results'/'native.csv'))
    diffs=[]
    dense_diffs=[]
    for l,attention in enumerate(out.attentions):
        p=attention.numpy()
        v=captured[l].reshape(72,64,H,64).transpose(1,2).numpy()
        proj=net.encoder.layer[l].attention.output.dense
        w=proj.weight.T.numpy()
        bias=proj.bias.numpy()
        X=v@w.reshape(H,64,-1)
        D=(p@X).sum(1)+bias
        dense_diffs.append(abs(D-dense[l].numpy()).max())
        if name=='mini' and l==1:
            with np.load(root/'results'/'native.npz',allow_pickle=False) as s:
                for k,y in [('P',p[0]),('V',X[0]),('D',D[0])]:
                    assert abs(s[k]-y).max()<1e-10
            # Independent scalar replacement directly on the reference hidden states.
            with np.load(root/'results'/'fitted.npz',allow_pickle=False) as s:
                x=out.hidden_states[1]
                def project(k):return x@torch.from_numpy(s[k])+torch.from_numpy(s[k+'_bias'])
                q=project('query').transpose(1,2)
                k=project('key').transpose(1,2)
                T=(q.unsqueeze(3)*k.unsqueeze(2)).softmax(dim=-1).mean(1)
            merged=attention@captured[l].reshape(72,64,H,64).transpose(1,2)
            merged[:,3]=T@captured[l][:,:,192:]
            modified=proj(merged.transpose(1,2).reshape(72,64,-1))
            rel=torch.linalg.matrix_norm(modified-dense[l])/torch.linalg.matrix_norm(dense[l])
            tv=(T-attention[:,3]).abs().sum((1,2))/128
            z=torch.stack((rel,tv),dim=1).numpy()
            raw=np.loadtxt(root/'results'/'fitted.csv',delimiter=',',skiprows=1)
            assert np.array_equal(raw[:,0],np.repeat(native.BOOKS,native.COUNT))
            assert np.array_equal(raw[:,1],np.tile(np.arange(native.FIRST,native.LAST+1),3))
            print('72 fitted replacements, max metric difference',np.max(abs(z-raw[:,2:])))
            assert np.max(abs(z-raw[:,2:]))<1e-10
        for a in native.evaluate(name,l,p,v,w,bias):
            row=np.array([a[k] for k in native.METRICS])
            old=saved[tuple(a[k] for k in native.FIELDS)]
            diffs.append(abs(row-old))
            limits=np.array([.05,.05,.05,.1,.1,.1])
            assert ((row>limits)==(old>limits)).all()
    print(name,len(diffs),'native tables, max metric difference',np.max(diffs),
          'max dense discrepancy',max(dense_diffs))
    assert len(diffs)==72*L*H and max(dense_diffs)<1e-10 and np.max(diffs)<1e-9
for m in ['tiny','mini']:run(m)

