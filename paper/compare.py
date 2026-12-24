"""Reproduce the Mini layer 2 comparison, including coordinates in Figure 1."""
from pathlib import Path
import csv
from statistics import mean
base=Path(__file__).resolve().parent/'results'
def records(name):
    with (base/name).open() as f:
        for x in csv.DictReader(f):
            yield (int(x['book']),int(x['window'])), x
def main(coordinates=True):
    fitted={k:float(x['relative']) for k,x in records('fitted.csv')}
    bounds={k:(float(x['single_lower']),float(x['joint_lower'])) for k,x in records('native.csv')
            if (x['model'],x['layer'],x['head'])==('mini','2','1')}
    assert len(fitted)==len(bounds)==72 and fitted.keys()==bounds.keys()
    x,y=zip(*(bounds[k] for k in fitted))
    z=list(fitted.values())
    for name,series in zip(['Head 1, alone','Head 1, with compensation','Head 4, fitted'],[x,y,z]):
        print(name,min(series),mean(series),max(series),sum(t>.20 for t in series))
    assert min(x)>.235 and min(y)>.176 and mean(y)>.22 and max(z)<.203
    assert sum(t>.2 for t in y)==66 and sum(t>.2 for t in z)==1
    assert sum(a>b for a,b in zip(y,z))==70
    assert [k for k,v in fitted.items() if v>.20]==[(11,98)]
    if not coordinates:return
    for a in (x,y,z):
        print(' '.join(f'({i+3*(i//24)},{100*t:.3f})' for i,t in enumerate(a)))
if __name__=='__main__':main()
