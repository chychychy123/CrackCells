"""One sequential queue, no downloads and no original test set."""
import os,sys,hashlib,json,math,time,random,platform
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import Net,criterion,evidence
E=Path(__file__).resolve().parent
R=E.parent
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
 t=p.with_suffix('.writing');t.write_text(json.dumps(x,allow_nan=False,indent=1));t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
def make_masks(y,t):
 # y original label, no interpolation
 n,H,W=y.shape
 on=np.pad(y,((0,0),(t,t),(t,t))).reshape(n,(H+2*t)//4,4,(W+2*t)//4,4).any(axis=(2,4))
 on=on.repeat(4,1).repeat(4,2)[:,t:t+H,t:t+W]
 w=y.astype(np.float32)
 assert np.all(on[y])
 reached=y
 for d in range(1,4):
  a=reached.copy();a[:,1:] |=reached[:,:-1]; a[:,:-1]|=reached[:,1:]
  b=a.copy(); b[:,:,1:] |=a[:,:,:-1]; b[:,:,:-1]|=a[:,:,1:]
  m=b & ~reached
  v=(on & m).sum((1,2)) / m.sum((1,2)).clip(min=1)
  w+=v[:,None,None].astype(np.float32)*m
  assert np.abs((w*m).sum((1,2),dtype=np.float64)-(on&m).sum((1,2))).max()<0.001
  reached=b
 assert np.all(~on|reached)
 mass=on.sum((1,2))
 assert np.max(np.abs(mass-w.sum((1,2),dtype=np.float64)))<.001
 return on.astype(np.float32),w,mass
def pixel_counts(z,y):
 a=z>0;b=y>0
 return torch.stack([v.sum((1,2,3)) for v in (a&b,a&~b,~a&b,~a&~b)],1)
def main(ds,s,case,cache):
 start=time.monotonic()
 name=ds+'_'+case+'_'+str(s)
 p=R/'runs'/name;p.mkdir()
 print(time.strftime('%FT%T%z'),name,'START',flush=True)
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 net=Net(0 if case=='B' else 2 if case=='P' else 4)
 common=hashlib.sha256()
 for k,v in net.state_dict().items():
  if not k.startswith('support.'):common.update(v.numpy().tobytes())
 torch.save(net.state_dict(),p/'initial.pt')
 net=net.cuda().to(memory_format=torch.channels_last)
 n,x,y,ids,weight,masses=cache
 vx,vy=x[n:],y[n:]
 def trans(xx):return evidence(xx,0).contiguous(memory_format=torch.channels_last)
 bs=16;steps=720
 arr=torch.cat([torch.cat([trans(t) for t in x[:n].split(32)]),y[:n]],1).flatten(2)
 use=case in ['D0','D2','J0','J2']
 if use:
  w=weight[case].flatten(1);den=masses[case[-1]]
 base=torch.arange(224*224,device='cuda').reshape(224,224)
 d4=torch.stack([torch.rot90(x,r,(0,1)).flatten() for x in (base,base.flip(1)) for r in range(4)])
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001,fused=True)
 rng=np.random.default_rng(s)
 order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*bs/n))])[:steps*bs].reshape(steps,bs)
 aug=rng.integers(8,size=order.shape);np.savez(p/'order.npz',order=order,dihedral=aug)
 pair=hashlib.sha256(order.tobytes()+aug.tobytes()).hexdigest()
 idx=torch.from_numpy(order).cuda();aug_t=torch.from_numpy(aug).cuda()
 losses=[];net.train();torch.cuda.reset_peak_memory_stats()
 for j in range(steps):
  lr=1e-5+.5*(.001-1e-5)*(1+math.cos(math.pi*j/719))
  opt.param_groups[0]['lr']=lr
  ix=idx[j];perm=d4[aug_t[j]]
  batch=arr[ix].gather(2,perm.unsqueeze(1).expand(-1,4,-1)).reshape(bs,4,224,224)
  a=batch[:,:3].contiguous(memory_format=torch.channels_last);b=batch[:,3:]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=net(a)
  if use:
   z,q,_=out
   weight_map=w[ix].gather(1,perm).reshape(bs,1,224,224)
   if j==0:
    t=int(case[-1])
    chk=F.max_pool2d(F.pad(b,(t,t,t,t)),4)
    chk=F.interpolate(chk,scale_factor=4,mode='nearest')[:,:,t:t+224,t:t+224]
    assert torch.equal(chk.sum((1,2,3)),den[ix])
    assert torch.allclose(weight_map.sum((1,2,3)),den[ix],atol=.005,rtol=1e-6)
    assert torch.all(weight_map[b>0]==1)
    if case[0]=='J':assert torch.equal(chk,weight_map)
   # Same Presence targets and direct pixels for both origins.
   per=F.binary_cross_entropy_with_logits(z,b,reduction='none')
   loss=criterion((z,q,None),b)+.5*((per*weight_map).sum((1,2,3))/den[ix].clamp_min(1)).mean()
   if j==0 and case=='J0':assert torch.allclose(loss,criterion(out,b),atol=1e-6)
  else:loss=criterion(out,b)
  loss.backward();opt.step();losses.append(loss.detach())
  if (j+1)%30==0:
   trace=torch.stack(losses[-30:]).tolist();assert all(map(math.isfinite,trace))
   net.eval()
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    val=torch.cat([net(trans(xx))[0] for xx in vx.split(bs)])
   assert torch.isfinite(val).all()
   ct=pixel_counts(val,vy).cpu().numpy()
   tp,fp,fn,_=ct.T.astype(float);div=2*tp+fp+fn
   score=float(np.divide(2*tp,div,out=np.ones_like(tp),where=div>0).mean())
   row=dict(step=j+1,lr=lr,train_loss=np.mean(trace),all_losses=trace,val=score,elapsed=time.monotonic()-start)
   with (p/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
   if j in [29,119,239,359,479,599,719]:print(name,'step',j+1,'val',score,'elapsed',round(row['elapsed'],2),flush=True)
   assert row['elapsed']<3600
   net.train()
 pr=val.float().sigmoid()[:,0].cpu().numpy()
 assert np.array_equal(pr>.5,(val[:,0]>0).cpu().numpy())
 np.savez_compressed(p/'pred.npz',prob=pr,ids=ids[n:],counts=ct)
 torch.save(dict(weights=net.state_dict(),adam=opt.state_dict(),steps=720,seed=s,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),numpy_rng=rng.bit_generator.state,python_rng=random.getstate()),p/'last.pt')
 done=dict(run=name,ds=ds,arm=case,seed=s,params=sum(q.numel() for q in net.parameters()),common=common.hexdigest(),order=pair,steps=720,terminal_val=score,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),files={k.name:sha(k) for k in p.iterdir()})
 save(p/'complete.json',done)
 print(time.strftime('%FT%T%z'),name,'DONE',round(score,6),round(done['seconds'],2),flush=True)
def data(ds):
 f=R/'data'/(ds+'.npz');manifest=read(f.with_suffix('.json'))
 assert sha(f)==manifest['sha']
 with np.load(f) as dat:n=int(dat['n']); x=dat['x'];y=dat['y'];ids=dat['ids']
 assert n==manifest['n'] and list(ids)==manifest['ids']
 for k,a in [('x',x),('y',y)]:assert [hashlib.sha256(i.tobytes()).hexdigest() for i in a]==manifest[k]
 assert y.shape==x.shape==(len(ids),224,224) and y.dtype==np.bool_
 w={};mass={}
 for off in ['0','2']:
  hard,soft,m=make_masks(y[:n],int(off))
  for a,k in [(hard,'J'),(soft,'D')]:w[k+off]=torch.from_numpy(a).cuda()
  mass[off]=torch.from_numpy(m).cuda().float()
 return n,torch.from_numpy(x).cuda().float().unsqueeze(1)/255,torch.from_numpy(y).cuda().float().unsqueeze(1),ids,w,mass
if __name__=='__main__':
 torch.set_num_threads(2)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
 env=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,card=torch.cuda.get_device_name(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],numpy=np.__version__,source={p.name:sha(p) for p in E.iterdir() if p.is_file()})
 save(R/'environment.json',env);print(env,flush=True)
 for ds in ['CrackForest','CrackTree260','DeepCrack']:
  for wait in range(2400):
   f=R/'data'/(ds+'.json')
   if f.exists() and f.stat().st_size==read(E/'plan.json')[ds]['manifest_bytes']:break
   time.sleep(2)
  assert sha(f)==read(E/'plan.json')[ds]['manifest_sha']
  cache=data(ds)
  for i,s in enumerate([1240,1241,1242]):
   cases=['B','P','J0','J2','D0','D2']
   for case in cases[2*i:]+cases[:2*i]:main(ds,s,case,cache)
   d=[read(R/'runs'/(ds+'_'+c+'_'+str(s))/'complete.json') for c in cases]
   assert len({(v['common'],v['order']) for v in d})==1
  del cache
 print('ALL 54 PAIRED RUNS COMPLETE',flush=True)
