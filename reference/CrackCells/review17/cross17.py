"""Only the locked U and In models and two OUT-OF-DOMAIN targets per model."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch,json,sys,hashlib,time,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; R=P.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/'newseeds/model.py')=='4855a3ad4365dfda02e4f05a0a3ae7608b0ce861c0f517b54651aa03bff26028'
sys.path.insert(0,str(R/'newseeds'))
from model import Net,evidence
out=P/'cross17';out.mkdir()
torch.set_num_threads(3);torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
ds=['DeepCrack','CrackForest','CrackTree260']
meta=json.loads((R/'data/index.json').read_text())
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@torch.inference_mode()
def go():
    start=time.monotonic()
    data={};dig={}; keep={};allruns=[];rows=[]
    for d in ds:
        fn=R/'data'/(d+'.npz')
        assert sha(fn)==meta[d]['cache_sha']
        with np.load(fn) as src:
            xx=src['x']
            data[d]=(xx,src['y'])
            dig[d]=[hashlib.sha256(im.tobytes()).hexdigest() for im in xx]
    for s in ds:
        seen={dig[s][i] for i in list(meta[s]['train'])+list(meta[s]['val'])}
        for d in ds:
            if s==d:continue
            keep[s+'_'+d]=[i for i in meta[d]['test'] if dig[d][i] not in seen]
            assert len(keep[s+'_'+d])>0
    (out/'splits.json').write_text(json.dumps(dict(keep=keep,hashes=dig),indent=1))
    print('retained', {k:len(v) for k,v in keep.items()},flush=True)
    for s in ds:
        for seed in range(1234,1240):
            for arm,code in [('U',0),('In',4)]:
                fn='newseeds' if seed>1236 else 'support_audit' if arm=='In' else 'res18'
                name=s+'_'+arm+'_'+str(seed)
                p=R/fn/'runs'/name
                sel=json.loads((p/'selection.json').read_text())
                assert sel==json.loads((R/fn/'selection_frozen.json').read_text())[name]
                assert sel['best_sha']==sha(p/'best.pt')
                if not code:base=sel
                assert (base['order'],base['common'])==(sel['order'],sel['common'])
                model=Net(code,64);sd=torch.load(p/'best.pt',map_location='cpu',weights_only=True)
                model.load_state_dict(sd);model.eval();model.to(memory_format=torch.channels_last)
                for d in ds:
                    if d==s:continue
                    idx=keep[s+'_'+d]
                    xx,yy=data[d]
                    x=torch.from_numpy(xx[idx]).float()[:,None]/255
                    y=yy[idx].astype(bool)
                    ids=np.array([meta[d]['ids'][i] for i in idx])
                    pred=torch.cat([model(evidence(t,0).contiguous(memory_format=torch.channels_last))[0] for t in x.split(8)])[:,0]
                    assert torch.isfinite(pred).all()
                    a=pred.numpy()>0
                    tp=(a&y).sum((1,2));fp=(a&~y).sum((1,2));fnc=(~a&y).sum((1,2))
                    f=np.divide(2*tp,2*tp+fp+fnc,out=np.ones_like(tp,dtype=float),where=(2*tp+fp+fnc)>0)
                    dst=out/(name+'_'+d+'.npz')
                    np.savez_compressed(dst,ids=ids,score=pred.sigmoid().numpy(),mask=a,counts=np.stack([tp,fp,fnc],1))
                    allruns.append(dict(source=s,target=d,seed=seed,arm=arm,f1=f.mean(),weight=sel['best_sha'],n=len(idx),file=dst.name,sha=sha(dst)))
                    for i,key in enumerate(ids):
                        rows.append(dict(source=s,target=d,seed=seed,arm=arm,id=key,tp=tp[i],fp=fp[i],fn=fnc[i],f1=f[i]))
                assert all(torch.equal(a.cpu(),sd[k]) for k,a in model.state_dict().items())
                print(name,round(time.monotonic()-start,1),flush=True)
    assert len(allruns)==72
    table('runs.csv',allruns);table('images.csv',rows)
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.monotonic()-start,torch=torch.__version__,runs=len(allruns),images=len(rows),sha={p.name:sha(p) for p in out.iterdir()}),indent=1))
if __name__=='__main__':go()
