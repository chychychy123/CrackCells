from pathlib import Path
import os,sys,json,time,hashlib,csv,zipfile
import numpy as np, torch
from fit import init,sets,meta,audit,r,q
from model import Net,evidence
from phases import groups,midranks,histogram,contrast,occupancy
z=Path(__file__).resolve().parent
def st(net):
 h=hashlib.sha256()
 for x in net.state_dict().values(): h.update(x.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def get(ds,seed,arm,x,y,ids):
 name=('res' if arm=='Rnd' else 'long')+f'_{ds}_{arm}_{seed}'
 src=r/'runs'/name
 ref=q.read(src/'complete.json');ck=src/'last.pt'
 assert ref['steps']==(720 if arm=='Rnd' else 1440) and ref['arm']==arm and ref['seed']==seed
 assert q.sha(ck)==ref['files']['last.pt']
 if arm=='Rnd':audit(ds,seed)
 out=z/name;out.mkdir(exist_ok=True)
 dest=out/'done.json'
 if dest.exists():
  old=q.read(dest)
  assert old['src']==ref and all(q.sha(out/k)==v for k,v in old['files'].items())
  return
 net=Net(4);net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['weights'])
 net=net.cuda().to(memory_format=torch.channels_last).eval();base=st(net)
 b=torch.nn.functional.pad(x,(1,1,1,1),mode='replicate')
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for dy,dx in shifts+([(0,0)] if arm=='Rnd' else []):
   u=b[:,:,1-dy:225-dy,1-dx:225-dx]
   p=torch.cat([net(evidence(t,0).contiguous(memory_format=torch.channels_last))[0] for t in u.split(16)])
   assert torch.isfinite(p).all()
   prob=p[:,0].float().sigmoid().cpu().numpy()
   np.savez(out/f'{dy}_{dx}.npz',prob=prob,ids=ids)
 assert st(net)==base
 q.save(dest,dict(src=ref,state=base,files={f.name:q.sha(f) for f in out.glob('*.npz')}))
 print(name,'DONE',time.strftime('%FT%T%z'),flush=True)
def dump(fname,rows):
 with (z/fname).open('w',newline='') as f:
  t=csv.DictWriter(f,fieldnames=rows[0]);t.writeheader();t.writerows(rows)
def fetch(d,fn,files,check):
 f=d/fn;assert q.sha(f)==files[fn]
 with np.load(f) as a:
  assert a['ids'].tolist()==check.tolist()
  p=a['prob'];assert p.shape==(len(check),224,224) and p.dtype==np.float32 and p.min()>=0 and p.max()<=1
  return p
def score():
 summary=[];per=[];counts=[];ranks=[]
 for ds in sets:
  x,y,ids=inputs(ds)
  a=r.parent/'data'/(ds+'.npz')
  assert q.sha(a)==q.read(a.with_suffix('.json'))['sha']
  with np.load(a) as data:n=int(data['n']);vy,vi=data['y'][n:],data['ids'][n:]
  near,lab,pop,w=groups(vy,4)
  core=y[:,8:216,8:216];old=occupancy(y,4,0,0)[:,8:216,8:216]
  border=np.pad(y,((0,0),(1,1),(1,1))); dm=np.zeros_like(core,'i1');reach=y.copy()
  for d in range(1,4):
   new=reach.copy();pad=np.pad(reach,((0,0),(1,1),(1,1)))
   for j in [-1,0,1]:
    for k in [-1,0,1]:new|=pad[:,1+j:225+j,1+k:225+k]
   dm[(new&~reach)[:,8:216,8:216]]=d;reach=new
  bins={}
  for dy,dx in shifts:
   mov=occupancy(border[:,1-dy:225-dy,1-dx:225-dx],4,0,0)[:,8+dy:216+dy,8+dx:216+dx]
   flip=old!=mov;assert (dm[flip]>0).all()
   loc=np.flatnonzero(flip)
   bins[dy,dx]=loc,(loc//(208*208))*6+2*(dm.ravel()[loc]-1)+old.ravel()[loc]
  for seed in (1240,1241,1242):
   paired=set()
   for arm in ['Rnd']+(['J0','D0'] if seed==1240 or ds=='CrackTree260' else []):
    name=('res' if arm=='Rnd' else 'long')+f'_{ds}_{arm}_{seed}'
    out=z/name;rec=q.read(out/'done.json');ref=rec['src']
    meta0=dict(dataset=ds,arm=arm,seed=seed,steps=ref['steps'])
    if arm=='Rnd':
     p=fetch(out,'0_0.npz',rec['files'],ids)
     vv=[]
     for model,k in ((r/'runs'/name,'Rnd'),(r.parent/'runs'/f'{ds}_P_{seed}','P'),(r.parent/'runs'/f'{ds}_J0_{seed}','J0'),(r.parent/'runs'/f'{ds}_D0_{seed}','D0')):
      inf=q.read(model/'complete.json')
      assert (inf['common'],inf['order'])==(ref['common'],ref['order'])
      v=fetch(model,'pred.npz',inf['files'],vi)
      vv.append(histogram(lab,len(vi),4,midranks(v,vy,near)).sum(0))
     for label,i in [('Rnd',0),('J0',2),('D0',3)]:
      C=contrast(vv[i],vv[1],pop,w)[0]
      ranks.append(dict(dataset=ds,seed=seed,arm=label,span=np.ptp(C),**{'C'+str(l):b for l,b in enumerate(C)}))
    else:
     orig=r/'predictions'/name;man=q.read(orig/'receipt.json')
     assert man['source']==ref and man['model_before_after']==rec['state']
     paired.add((ref['common'],ref['order']))
     p=fetch(orig,ds+'_0_0.npz',man['files'],ids)
    values,c=np.unique(p[y],return_counts=True);tp=c[::-1].cumsum()[::-1];den=p.size-np.searchsorted(np.sort(p.ravel()),values,side='left')
    ap=float(np.dot(c.astype(float),tp/den)/tp[0])
    pred=p>.5;tp=(pred&y).sum((1,2));fp=(pred&~y).sum((1,2));fn=(~pred&y).sum((1,2))
    den=2*tp+fp+fn;f=np.divide(2*tp,den,out=np.ones(len(y)),where=den>0)
    both=np.zeros((len(y),6,3));ma=[];fl=[]
    for dy,dx in shifts:
     u=fetch(out,f'{dy}_{dx}.npz',rec['files'],ids)[:,8+dy:216+dy,8+dx:216+dx]
     t=p[:,8:216,8:216];delta=u.astype(float)-t;change=(u>.5)!=(t>.5)
     ma.append(np.abs(delta).mean((1,2)));fl.append(change.mean((1,2)))
     idx,group=bins[dy,dx];v=delta.ravel()[idx]
     both+=np.stack([np.bincount(group,weights=b,minlength=len(y)*6).reshape(len(y),6) for b in (np.ones(len(v)),v,np.abs(v))],-1)
    tot=both.sum(0);assert min(tot[:,0])>0
    Q=100*np.mean(tot[:,2]/tot[:,0]);S=100*np.mean(tot[:,1]/tot[:,0]*np.tile([-1,1],3))
    summary.append(dict(**meta0,AP=100*ap,F1=100*f.mean(),Q=Q,S=S,MAE=100*np.mean(ma),flips=100*np.mean(fl),events=int(tot[:,0].sum()),seconds=ref['seconds'],weight=ref['files']['last.pt'],init=ref['common'],order=ref['order']))
    for i,img in enumerate(ids):
     per.append(dict(**meta0,image=img,tp=tp[i],fp=fp[i],fn=fn[i],F1=f[i],MAE=np.mean(ma,0)[i],flips=np.mean(fl,0)[i]))
     for h,(n,b,c) in enumerate(both[i]):
      counts.append(dict(**meta0,image=img,d=h//2+1,event=['enter','exit'][h%2],n=int(n),dp=b,ab=c))
    print('scored',name,flush=True)
   assert len(paired)<=1
 assert (len(summary),len(ranks))==(19,27)
 dump('summary.csv',summary);dump('per.csv',per);dump('counts.csv',counts);dump('ranks.csv',ranks)
def inputs(ds):
 p=r/'test'/(ds+'.npz');assert q.sha(p)==q.read(p.with_suffix('.json'))['sha']
 with np.load(p) as f:return f['x'],f['y'],f['ids']
shifts=[(1,0),(-1,0),(0,1),(0,-1)]
if __name__=='__main__':
 if sys.argv[1]=='eval':
  init()
  for ds in sets:
   x,y,ids=inputs(ds);x=torch.from_numpy(x).cuda().float().unsqueeze(1)/255
   for seed in (1240,1241,1242):
    for arm in ['Rnd']+(['J0','D0'] if seed==1240 or ds=='CrackTree260' else []):
     get(ds,seed,arm,x,y,ids)
 elif sys.argv[1]=='score':score()
