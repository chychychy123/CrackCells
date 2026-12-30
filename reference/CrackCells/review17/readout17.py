"""Validation-side readout intervention. GPU is not visible. No test image access for inference."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch, json, hashlib, csv, sys, time
import numpy as np
from pathlib import Path
from torch.nn import functional as F
P=Path(__file__).resolve().parent; R=P.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/'newseeds/model.py')=='4855a3ad4365dfda02e4f05a0a3ae7608b0ce861c0f517b54651aa03bff26028'
sys.path.insert(0,str(R/'newseeds'))
from model import Net, evidence
cfg=json.loads((R/'data/index.json').read_text())
out=P/'val17';out.mkdir()
torch.set_num_threads(3);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
def f1(a,y):
    tp=(a&y).sum((1,2));de=a.sum((1,2))+y.sum((1,2))
    return np.divide(2*tp,de,out=np.ones_like(tp,dtype='float64'),where=de>0)
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@torch.inference_mode()
def go():
    start=time.monotonic()
    rows=[]; allval=[]; thresholds=[];cal=[]
    for ds in ('DeepCrack','CrackForest','CrackTree260'):
        m=cfg[ds]; data=R/'data'/(ds+'.npz'); assert sha(data)==m['cache_sha']
        assert not set(m['val']) & set(m['test'])
        with np.load(data) as src:
            x=torch.from_numpy(src['x'][m['val']]).float()[:,None]/255
            y=src['y'][m['val']].astype(bool)
        ids=np.array([m['ids'][i] for i in m['val']])
        for seed in range(1234,1240):
            for arm,code in [('U',0),('In',4),('S',1)]:
                fn='newseeds' if seed>1236 else 'support_audit' if arm=='In' else 'res18'
                name=ds+'_'+arm+'_'+str(seed)
                p=R/fn/'runs'/name
                sel=json.loads((p/'selection.json').read_text())
                assert sel==json.loads((R/fn/'selection_frozen.json').read_text())[name]
                assert sel['best_sha']==sha(p/'best.pt')
                model=Net(code,64); sd=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(sd);model.eval();model.to(memory_format=torch.channels_last)
                outs=[model(evidence(t,0).contiguous(memory_format=torch.channels_last)) for t in x.split(8)]
                assert all(torch.equal(a.cpu(),sd[k]) for k,a in model.state_dict().items())
                h=torch.cat([o[2] for o in outs])
                fine=h.sigmoid()[:,0].numpy()
                maps={'fine':fine}
                if code:
                    s=torch.cat([o[1] for o in outs]);q=F.interpolate(s.sigmoid(),scale_factor=4,mode='nearest')[:,0].numpy()
                    maps.update(product=fine*q,hard=fine*(q>.5))
                for v in maps.values():assert np.isfinite(v).all()
                np.savez_compressed(out/(name+'.npz'),ids=ids,h=h[:,0].numpy(),s=s[:,0].numpy() if code else np.array([]))
                natural='product' if code==1 else 'fine'
                row=dict(ds=ds,seed=seed,arm=arm,sha=sel['best_sha'],saved_val=sel['validation'])
                for read in ['fine','product','hard']:
                    if read in maps:
                        v=f1(maps[read]>.5,y);row[read]=v.mean()
                        for key,f in zip(ids,v):allval.append(dict(ds=ds,seed=seed,arm=arm,readout=read,id=key,f1=f))
                    else:row[read]=''
                row['cpu_delta']=row[natural]-sel['validation']
                rows.append(row)
                grid=[(i,float(f1(maps[natural]>(i/20),y).mean())) for i in range(1,20)]
                choice=max(grid,key=lambda z:(z[1],-abs(z[0]-10),-z[0]))
                thresholds.append(dict(ds=ds,seed=seed,arm=arm,threshold=choice[0]/20,validation=choice[1],curve=grid,src=fn))
                print(name,row['cpu_delta'],round(time.monotonic()-start,1),flush=True)
    table('val.csv',rows); table('val_images.csv',allval)
    assert len(thresholds)==54
    (out/'fixed_thresholds.json').write_text(json.dumps(thresholds,indent=2))
    # Calibration contrast only reads predictions of the locked models, once cutoffs are fixed.
    for v in thresholds:
        ds=v['ds'];m=cfg[ds];name=ds+'_'+v['arm']+'_'+str(v['seed'])
        with np.load(R/'data'/(ds+'.npz')) as src:y=src['y'][m['test']].astype(bool)
        dest=R/v['src']/'runs'/name/'clean'
        assert sha(dest/'pred.npz')==json.loads((dest/'index.json').read_text())['files']['pred.npz']
        with np.load(dest/'pred.npz') as pred:
            assert list(pred['ids'].astype(str))==[m['ids'][i] for i in m['test']]
            p=pred['prob']
            a=f1(p>.5,y);b=f1(p>v['threshold'],y)
            assert abs(a.mean()-json.loads((dest/'index.json').read_text())['macro_F1'])<1e-7
            for key,fa,fb in zip(pred['ids'],a,b):
                cal.append(dict(ds=ds,seed=v['seed'],arm=v['arm'],id=key,threshold=v['threshold'],f1=fa,calibrated=fb))
    table('calibrated.csv',cal)
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,torch=torch.__version__,n=len(rows),sha={p.name:sha(p) for p in out.iterdir()}),indent=1))
if __name__=='__main__':go()
