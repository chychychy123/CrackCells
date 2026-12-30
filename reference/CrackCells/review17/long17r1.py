"""Read the long schedule's saved predictions. No inference."""
import numpy as np
from pathlib import Path
from metrics17 import curve,analyze_curve
from phase17 import read,sha,table,partition
H=Path(__file__).resolve().parent;R=H.parent
ds='CrackTree260';m=read(R/'data/index.json')[ds]
assert sha(R/'data/CrackTree260.npz')==m['cache_sha']
with np.load(R/'data/CrackTree260.npz') as a:y=a['y'][m['test']].astype(bool)
near,bins,N,w=partition(y)
raw=[]
for seed in (1234,1235,1236):
 for arm in ['U','In','Aux','Local','S']:
    parent=R/('long' if arm in ['U','S'] else 'duration')
    n=ds+'_'+arm+'_'+str(seed)
    folder=parent/'runs'/n
    sel=read(folder/'selection.json')
    assert sel==read(parent/'selection_frozen.json')[n] and sel['steps']==1440
    fn=folder/'clean/pred.npz';assert sha(fn)==read(folder/'clean/index.json')['files'][fn.name]
    with np.load(fn) as obj:
        p=obj['prob'];assert list(obj['ids'])==[m['ids'][i] for i in m['test']]
    if arm=='U':base=sel;target=((p>.5)&y).sum()
    assert base['common']==sel['common'] and base['order']==sel['order']
    mask=np.zeros(y.size,bool);mask[near]=bins[0]%2==0
    tp=((p>.5)&y).sum();fp=((p>.5)&~y).sum()
    c=curve(p,y,mask.reshape(y.shape)|y)
    u=analyze_curve(c,int(target),int(fp if arm=='U' else base_fp),len(y))
    if arm=='U':base_fp=fp
    raw.append(dict(seed=seed,arm=arm,sha=sha(fn),P05=tp/(tp+fp),R05=tp/y.sum(),**u))
table(H/'long17.csv',raw)

