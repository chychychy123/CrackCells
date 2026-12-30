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
from backbones import build
def weights(b,k,r,c,dist):
 # first grid boundary in nonnegative quadrant is r,c
 a,l=(-r)%k,(-c)%k
 gt=F.pad(b,(l,(-224-l)%k,a,(-224-a)%k))
 m=F.max_pool2d(gt,k).repeat_interleave(k,2).repeat_interleave(k,3)[:,:,a:a+224,l:l+224]
 if not dist:return m
 reached=b
 w=b
 for d in range(1,k):
  wider=F.max_pool2d(reached,3,1,1)
  ring=wider-reached
  w=w+ring*((ring*m).sum((2,3),keepdim=True)/ring.sum((2,3),keepdim=True).clamp_min(1))
  reached=wider
 return w
def grid(case):
 t=case[1:]
 if len(t)==1:return 4,int(t),int(t)
 if t in ['13','10','11']:return 4,int(t[0]),int(t[1])
 return int(t[0]),int(t[1]),int(t[1])
def pixel_counts(z,y):
 a=z.float().sigmoid()>.5;b=y>0
 return torch.stack([v.sum((1,2,3)) for v in (a&b,a&~b,~a&b,~a&~b)],1)
def main(ds,s,case,cache,arch,steps):
 start=time.monotonic()
 name=arch+'_'+ds+'_'+case+'_'+str(s)
 p=R/'runs'/name;p.mkdir()
 print(time.strftime('%FT%T%z'),name,'START',flush=True)
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 net=Net(0 if case=='B' else 4) if arch in ('res','long') else build(arch,case!='B')
 torch.manual_seed(s)
 common=hashlib.sha256()
 for k,v in net.state_dict().items():
  if not k.startswith('support.'):common.update(v.numpy().tobytes())
 torch.save(net.state_dict(),p/'initial.pt')
 net=net.cuda().to(memory_format=torch.channels_last)
 n,x,y,ids=cache
 vx,vy=x[n:],y[n:]
 def trans(xx):return evidence(xx,0).contiguous(memory_format=torch.channels_last)
 bs=16
 arr=torch.cat([torch.cat([trans(t) for t in x[:n].split(32)]),y[:n]],1).flatten(2)
 use=case!='B'
 if use:
  k,r,c=grid(case) if case!='Rnd' else (4,0,0)
  loc=np.random.default_rng(200000+s).integers(0,4,(steps,bs,2))
  if case=='Rnd':np.save(p/'phases.npy',loc)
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
  lr=1e-5+.5*(.001-1e-5)*(1+math.cos(math.pi*j/(steps-1)))
  opt.param_groups[0]['lr']=lr
  ix=idx[j];perm=d4[aug_t[j]]
  batch=arr[ix].gather(2,perm.unsqueeze(1).expand(-1,4,-1)).reshape(bs,4,224,224)
  a=batch[:,:3].contiguous(memory_format=torch.channels_last);b=batch[:,3:]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):out=net(a)
  if use:
   z,q,_=out
   if case=='Rnd':
    # a fresh origin per image and update, computed on the augmented annotation
    weight_map=torch.cat([weights(b[i:i+1],4,int(t[0]),int(t[1]),False) for i,t in enumerate(loc[j])])
   else:weight_map=weights(b,k,r,c,case[0]=='D')
   den=weight_map.sum((2,3),keepdim=False).flatten()
   if j==0:
    assert torch.all(weight_map[b>0]==1)
    if case!='Rnd':
     hard=weights(b,k,r,c,False)
     assert torch.allclose(hard.sum((1,2,3)),den,atol=.005,rtol=1e-6)
   per=F.binary_cross_entropy_with_logits(z,b,reduction='none')
   loss=criterion((z,q,None),b)+.5*((per*weight_map).sum((1,2,3))/den.clamp_min(1)).mean()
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
 
 np.savez_compressed(p/'pred.npz',prob=pr,ids=ids[n:],counts=ct)
 torch.save(dict(weights=net.state_dict(),adam=opt.state_dict(),steps=steps,seed=s,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),numpy_rng=rng.bit_generator.state,python_rng=random.getstate()),p/'last.pt')
 done=dict(run=name,ds=ds,arm=case,seed=s,params=sum(q.numel() for q in net.parameters()),common=common.hexdigest(),order=pair,steps=steps,terminal_val=score,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),files={k.name:sha(k) for k in p.iterdir()})
 save(p/'complete.json',done)
 print(time.strftime('%FT%T%z'),name,'DONE',round(score,6),round(done['seconds'],2),flush=True)
def data(ds):
 f=R.parent/'data'/(ds+'.npz');manifest=read(f.with_suffix('.json'))
 assert sha(f)==manifest['sha']
 with np.load(f) as dat:n=int(dat['n']); x=dat['x'];y=dat['y'];ids=dat['ids']
 assert n==manifest['n'] and list(ids)==manifest['ids']
 for k,a in [('x',x),('y',y)]:assert [hashlib.sha256(i.tobytes()).hexdigest() for i in a]==manifest[k]
 assert y.shape==x.shape==(len(ids),224,224) and y.dtype==np.bool_
 return n,torch.from_numpy(x).cuda().float().unsqueeze(1)/255,torch.from_numpy(y).cuda().float().unsqueeze(1),ids
if __name__=='__main__':
 torch.set_num_threads(2)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
 env=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,card=torch.cuda.get_device_name(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],numpy=np.__version__,source={p.name:sha(p) for p in E.iterdir() if p.is_file()})
 lane=int(sys.argv[1]);torch.cuda.set_per_process_memory_fraction(.23)
 save(R/('environment'+str(lane)+'.json'),env);print(env,flush=True)
 tasks=[]
 dslist=['CrackForest','CrackTree260','DeepCrack']
 for ds in dslist:
  for a in ['mit','plain']:
   for arm in ('B','J0','D0','J2','D2'):tasks.append((a,ds,1240,arm))
  for arm in ['J30','D30','J31','D31','J50','D50','J52','D52','J13','D13','Rnd']:tasks.append(('res',ds,1240,arm))
 for ds in dslist:
  for seed in ([1240,1241,1242] if ds=='CrackTree260' else [1240]):
   for arm in ('B','J0','D0'):tasks.append(('long',ds,seed,arm))
 for ds in dslist:
  for arm in ['J20','D20','J21','D21','J80','D80','J84','D84','J10','D10','J11','D11']:tasks.append(('res',ds,1240,arm))
 assert len(tasks)==len(set(tasks))==114
 batch=tasks[lane::3];save(R/('plan'+str(lane)+'.json'),batch)
 prev=None
 for arch,ds,seed,case in batch:
  if ds!=prev:
   if prev:del cache
   cache=data(ds);prev=ds
  name=arch+'_'+ds+'_'+case+'_'+str(seed)
  root=R/'runs'/name
  if (root/'complete.json').exists():
   assert read(root/'complete.json')['run']==name
   continue
  main(ds,seed,case,cache,arch,1440 if arch=='long' else 720)
 print('DONE lane',lane,flush=True)
