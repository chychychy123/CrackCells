import os,sys,json,time,hashlib,random,math
from pathlib import Path
E=Path(__file__).resolve().parent
import numpy as np
import torch
import torch.nn.functional as F
from model import Net,evidence,criterion
from PIL import Image

sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,a):
    t=p.with_suffix('.writing')
    t.write_text(json.dumps(a,indent=1,allow_nan=False));t.replace(p)
def summary(c):
    tp,fp,fn,tn=c.T.astype(float)
    return float(np.mean(np.divide(2*tp,2*tp+fp+fn,out=np.ones_like(tp),where=(2*tp+fp+fn)>0)))
def counts(z,y):
    a=z>0;b=y>0
    return torch.stack([(a&b).sum((1,2,3)),(a&~b).sum((1,2,3)),(~a&b).sum((1,2,3)),(~a&~b).sum((1,2,3))],1)

def run(ds,case,seed,phase):
    start=time.monotonic(); random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert torch.cuda.device_count()==1
    cfg=json.loads((E/'protocol.json').read_text())
    m=json.loads((E.parent/'data/index.json').read_text())[ds]
    name=ds+'_'+case+'_'+str(seed)
    p=E/'runs'/name
    data=E.parent/'data'/(ds+'.npz')
    assert sha(data)==m['cache_sha']
    first,second=cfg['variants'][case]
    bs=cfg['batch'];steps=cfg['steps']
    net=Net(second,cfg['width'])
    params=sum(q.numel() for q in net.parameters())
    shared=hashlib.sha256()
    for k,v in net.state_dict().items():
        if not k.startswith('support.'):shared.update(v.numpy().tobytes())
    if phase=='train':
        p.mkdir()
        torch.save(net.state_dict(),p/'initial.pt')
    else:
        sel=json.loads((E/'selection_frozen.json').read_text())[name]
        assert not (p/'test.json').exists() and sha(p/'best.pt')==sel['best_sha']
        net.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True))
    net=net.cuda().to(memory_format=torch.channels_last)
    print(name,phase,'params',params,'pytorch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(),flush=True)
    def read(k):
        with np.load(data) as a:
            x=torch.from_numpy(a['x'][m[k]]).cuda().float().unsqueeze(1)/255.
            y=torch.from_numpy(a['y'][m[k]]).cuda().float().unsqueeze(1)
        return x,y
    def transform(x):
        return evidence(x,first).contiguous(memory_format=torch.channels_last)
    @torch.inference_mode()
    def evaluate(x,y,stress=None):
        net.eval()
        out=[]
        for a in x.split(bs):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(transform(a))[0]
            out.append(z)
        z=torch.cat(out)
        assert torch.isfinite(z).all()
        c=counts(z,y).cpu().numpy()
        if stress is not None:
            d=p/stress;d.mkdir()
            prob=z.sigmoid()[:,0].cpu().numpy()
            hard=(z[:,0]>0).cpu().numpy()
            assert ((prob>.5)==hard).all() or (np.abs(z[(z.sigmoid()>.5)!=(z>0)].cpu().numpy())<1e-6).all()
            ids=[m['ids'][i] for i in m['test']]
            np.savez_compressed(d/'pred.npz',prob=prob,ids=np.array(ids),counts=c)
            for key,mask in zip(ids,hard):Image.fromarray(mask.astype('uint8')*255).save(d/(key+'.png'))
            save(d/'index.json',dict(macro_F1=summary(c),files={v.name:sha(v) for v in d.iterdir()}))
        return summary(c)
    if phase=='train':
        a,b=read('train');vx,vy=read('val')
        xx=torch.cat([transform(t) for t in a.split(32)])
        arr=torch.cat([xx,b],1).flatten(2)
        base=torch.arange(224*224,device='cuda').reshape(224,224)
        dihedral=torch.stack([torch.rot90(x,r,(0,1)).flatten() for x in (base,base.flip(1)) for r in range(4)])
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
        rng=np.random.default_rng(seed)
        orders=np.concatenate([rng.permutation(len(a)) for _ in range(math.ceil(steps*bs/len(a)))])[:steps*bs].reshape(steps,bs)
        aug=rng.integers(8,size=orders.shape)
        np.savez(p/'order.npz',order=orders,dihedral=aug)
        order_sha=hashlib.sha256(orders.tobytes()+aug.tobytes()).hexdigest()
        idx=torch.from_numpy(orders).cuda(); aug=torch.from_numpy(aug).cuda()
        best=-1;losses=[];last=0;net.train()
        for j in range(steps):
            lr=cfg['lr_min']+.5*(cfg['lr']-cfg['lr_min'])*(1+math.cos(math.pi*j/(steps-1)))
            opt.param_groups[0]['lr']=lr
            batch=arr[idx[j]].gather(2,dihedral[aug[j]].unsqueeze(1).expand(-1,4,-1)).reshape(bs,4,224,224)
            x=batch[:,:3].contiguous(memory_format=torch.channels_last);y=batch[:,3:]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x)
            loss=criterion(out,y)
            loss.backward();opt.step();losses.append(loss.detach())
            if (j+1)%cfg['val_every']==0:
                history=torch.stack(losses[last:]).tolist()
                assert all(map(math.isfinite,history))
                val=evaluate(vx,vy);net.train();last=j+1
                if val>best:
                    best=val;step=last
                    torch.save(net.state_dict(),p/'best.tmp');(p/'best.tmp').replace(p/'best.pt')
                row=dict(step=last,lr=lr,loss=float(np.mean(history)),all_step_losses=history,val=val,best=best,selected=step,elapsed=time.monotonic()-start)
                with (p/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print('step',last,'val',val,'best',best,'at',step,'seconds',row['elapsed'],flush=True)
                assert row['elapsed']<cfg['seconds_per_process']
        torch.save(dict(weights=net.state_dict(),adam=opt.state_dict(),steps=steps,seed=seed,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),numpy_rng=rng.bit_generator.state,python_rng=random.getstate()),p/'last.pt')
        save(p/'selection.json',dict(name=name,params=params,common=shared.hexdigest(),order=order_sha,steps=steps,best_step=step,validation=best,initial_sha=sha(p/'initial.pt'),best_sha=sha(p/'best.pt'),last_sha=sha(p/'last.pt'),seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
    else:
        net.eval()
        a,b=read('test')
        clean=evaluate(a,b,'clean')
        shadow=evaluate(a*(.55+.45*torch.linspace(0,1,224,device='cuda')) ,b,'shadow')
        save(p/'test.json',dict(name=name,n=len(a),clean=clean,shadow=shadow,best_sha=sha(p/'best.pt'),seconds=time.monotonic()-start))
        print('test',name,clean,shadow,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    phase,seed=sys.argv[1:3]
    for ds in json.loads((E/'protocol.json').read_text())['datasets']:
        for case in sys.argv[3:]:run(ds,case,int(seed),phase)
