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
from orbit_weights import make
def pixel_counts(z,y):
 a=z.float().sigmoid()>.5;b=y>0
 return torch.stack([v.sum((1,2,3)) for v in (a&b,a&~b,~a&b,~a&~b)],1)
def main(ds,s,case,cache,arch,steps):
 start=time.monotonic()
 name=arch+'_'+ds+'_'+case+'_'+str(s)
 p=R/'runs'/name;p.mkdir()
 print(time.strftime('%FT%T%z'),name,'START',flush=True)
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
 net=Net(0 if case=='B' else 4) if arch in ('res','long','orbit') else build(arch,case!='B')
 torch.manual_seed(s)
 common=hashlib.sha256()
 for k,v in net.state_dict().items():
  if not k.startswith('support.'):common.update(v.numpy().tobytes())
 torch.save(net.state_dict(),p/'initial.pt')
 net=net.cuda().to(memory_format=torch.channels_last)
 n,x,y,ids,W=cache
 vx,vy=x[n:],y[n:]
 def trans(xx):return evidence(xx,0).contiguous(memory_format=torch.channels_last)
 bs=16
 arr=torch.cat([torch.cat([trans(t) for t in x[:n].split(32)]),y[:n]],1).flatten(2)
 w=W[case].flatten(1)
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
  z,q,_=out
  wgt=w[ix].gather(1,perm).reshape(bs,1,224,224)
  loss=criterion((z,q,None),b)+.5*(F.binary_cross_entropy_with_logits(z,b,reduction='none')*wgt).sum((1,2,3)).mean()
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
 a,o,e,stats=make(y[:n])
 for flip in (0,1):
  for rot in range(4):
   def tf(m):return np.rot90(m[:,::(-1 if flip else 1)],rot,(1,2))
   aa,oo,ee,_=make(tf(y[:2]));assert np.allclose(aa,tf(a[:2]),atol=1e-13,rtol=0) and np.allclose(oo,tf(o[:2]),atol=1e-13,rtol=0)
 np.savez(R/'tables'/('orbit_budget_'+ds+'.npz'),mass=e,energy=stats,ids=ids[:n])
 W={k:torch.from_numpy(v.astype('f')).cuda() for k,v in zip('AO',(a,o))}
 return n,torch.from_numpy(x).cuda().float().unsqueeze(1)/255,torch.from_numpy(y).cuda().float().unsqueeze(1),ids,W
if __name__=='__main__':
 torch.set_num_threads(2)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
 env=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,card=torch.cuda.get_device_name(),uuid=os.environ['CUDA_VISIBLE_DEVICES'],numpy=np.__version__,source={p.name:sha(p) for p in E.iterdir() if p.is_file()})
 lane=3;torch.cuda.set_per_process_memory_fraction(.23)
 save(R/('environment'+str(lane)+'.json'),env);print(env,flush=True)

 tasks=[('orbit',ds,s,c) for ds in ('CrackForest','CrackTree260','DeepCrack') for s in (1240,1241,1242) for c in ('A','O')]
 save(R/'orbit_plan.json',tasks);prev=None
 for arch,ds,s,case in tasks:
  if ds!=prev:
   cache=data(ds);prev=ds
  main(ds,s,case,cache,arch,720)
  row=read(R/'runs'/f'orbit_{ds}_{case}_{s}'/'complete.json')
  ref=read(R.parent/'runs'/f'{ds}_J0_{s}'/'complete.json')
  assert ref['order']==row['order'] and ref['common']==row['common']
 print('ORBIT COMPLETE')
