"""Verify frozen outputs with the original Transformers attention block, offline."""
import os
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                  USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
from pathlib import Path
import argparse
import csv
import numpy as np
import torch
from safetensors.torch import load_file
import transformers
from transformers import BertTokenizer, BertModel, BertConfig

HERE=Path(__file__).resolve().parent
if not __debug__:raise SystemExit('Enable assertions')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper',type=Path,default=HERE.parent,help='Path to the v0.1.0 paper directory (default: anc/)')
parser.add_argument('--inputs',type=Path,required=True,help='Path to the six local BERT Mini and book files')
args=parser.parse_args()
data=args.inputs
results=HERE/'results'
print('PyTorch',torch.__version__,'Transformers',transformers.__version__,'NumPy',np.__version__)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
tok=BertTokenizer(vocab_file=str(data/'vocab.txt'),do_lower_case=True)
texts={11:'Alice was beginning',1342:'It is a truth universally acknowledged',1661:'To Sherlock Holmes she is always'}
ids=[]
keys=[]
for book,start in texts.items():
    raw=(data/f'{book}.txt').read_text(encoding='utf-8-sig')
    tokens=tok.convert_tokens_to_ids(tok.tokenize(raw[raw.index(start):][:60000]))
    for idx in range(81,105):
        ids.append(tok.build_inputs_with_special_tokens(tokens[(idx-1)*62:idx*62]))
        keys.append((book,idx))
ids=torch.tensor(ids)
assert ids.shape==(72,64)
config=BertConfig.from_json_file(str(data/'mini.json'))
config._attn_implementation='eager'
model=BertModel(config,add_pooling_layer=False)
w=load_file(str(data/'mini.safetensors'))
model.load_state_dict({k:w['bert.'+k] for k in model.state_dict()},strict=True)
model=model.double().eval()
layer=model.encoder.layer[1].attention
cache={}
def capture_v(mod,args,out):cache['vals']=out.clone()
def capture_dense(mod,args,out):
    if 'output' not in cache:
        cache.update(output=out.clone(),context=args[0].clone())
layer.self.value.register_forward_hook(capture_v)
layer.output.dense.register_forward_hook(capture_dense)
teacher=model(ids,attention_mask=torch.ones_like(ids),output_attentions=True,output_hidden_states=True)
x=teacher.hidden_states[1]
with (results/'windows.csv').open() as f:
    rows={}
    for r in csv.DictReader(f):
        group=(int(r['head']),r['model'])
        rows.setdefault(group,{})[int(r['book']),int(r['window'])]=[float(r['relative']),float(r['tv'])]
assert len(rows)==13
largest=0.
for (head,name),ref in rows.items():
    h=head-1
    p=teacher.attentions[1][:,h]
    if name=='uniform':
        t=torch.full_like(p,1/64)
    else:
        f=args.paper/'results/fitted.npz' if name=='mixture4' else results/f'h{head}_{name}.npz'
        with np.load(f,allow_pickle=False) as z:
            def linear(key):return x@torch.from_numpy(z[key])+torch.from_numpy(z[key+'_bias'])
            q,k=linear('query'),linear('key')
        if name=='mixture4':
            t=torch.stack([(q[:,:,j,None]*k[:,None,:,j]).softmax(-1) for j in range(4)]).mean(0)
        else:
            t=((q@k.transpose(1,2))/q.shape[-1]**.5).softmax(-1)
    sl=slice(64*h,64*h+64)
    context=cache['context'].clone()
    context[:,:,sl]=t@cache['vals'][:,:,sl]
    y=layer.output.dense(context)
    err=torch.linalg.matrix_norm(y-cache['output'])/torch.linalg.matrix_norm(cache['output'])
    tv=(t-p).abs().sum((1,2))/128
    delta=np.abs(torch.stack((err,tv),dim=1).numpy()-np.array([ref[key] for key in keys]))
    largest=max(largest,delta.max())
    assert delta.max()<1e-10,(head,name,delta.max())
print('PASS: 13 x 72 pairs of output and TV errors. Maximum absolute difference',float(largest))
