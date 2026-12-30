"""CPU verification of existing artifacts, no model inference. Run at the data root."""
import csv,json,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,maximum_filter
P=Path
def read(p):return json.loads(p.read_text())
def sha(p):
 m=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024**2),b''):m.update(chunk)
 return m.hexdigest()
def write(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def ratio(a,b,default=0):return float(a/b) if b else float(default)
def outline(x):
 b=x&~binary_erosion(x,structure=np.ones((3,3)),border_value=0)
 d=maximum_filter(b,size=5,mode='constant')
 return b,d
def cell(x):return x.reshape(56,4,56,4).any((1,3))
def score(key,a,g,c):
 tp,fp,fn,tn=map(int,c)
 assert (tp,fp,fn,tn)==(int((a&g).sum()),int((a&~g).sum()),int((~a&g).sum()),int((~a&~g).sum()))
 a1,a2=outline(a);g1,g2=outline(g)
 p=ratio((a1&g2).sum(),a1.sum());r=ratio((g1&a2).sum(),g1.sum())
 ac=cell(a);gc=cell(g);on=gc.repeat(4,0).repeat(4,1)
 return dict(**key,tp=tp,fp=fp,fn=fn,tn=tn,F1=ratio(2*tp,2*tp+fp+fn,1),IoU=ratio(tp,tp+fp+fn,1),precision=ratio(tp,tp+fp,int(not g.any())),recall=ratio(tp,tp+fn,int(not a.any())),BF1=ratio(2*p*r,p+r,int(not(a.any() or g.any()))),fpBG=ratio((a&~on).sum(),(~g).sum()),cellRecall=ratio((ac&gc).sum(),gc.sum(),int(not ac.any())))
group='newseeds'
f=P('newseeds')
assert (f/'pipeline.exitcode').read_text()=='0'
assert all(sha(f/k)==h for k,h in read(f/'freeze.json').items())
s=read(f/'selection_frozen.json')
cfg=read(f/'protocol.json')
data=read(P('data/index.json'))
out=P('audit_'+group);out.mkdir()
rows=[];done=[];pr=[];files=[];tr=0;near=0
for ds in cfg['datasets']:
 m=data[ds]
 raw=P('data')/(ds+'.npz');assert sha(raw)==m['cache_sha']
 with np.load(raw) as v:x,y=v['x'],v['y'].astype(bool)
 gt=y[m['test']]
 ids=[m['ids'][i] for i in m['test']]
 assert len(ids)==len(set(ids))
 if group=='res':
  # Fixed Train image closest to median foreground ratio. Test examples use seed 1234 and complete ordering.
  fl=np.array(m['train'])
  dens=y[fl].mean((1,2))
  j=fl[np.argmin(abs(dens-np.median(dens)))]
  shots=dict(train=x[j],trainMask=y[j],trainID=m['ids'][j],test=x[m['test']],gt=gt,ids=ids)
 for seed in cfg['seeds']:
  pair=set()
  for arm in cfg['variants']:
   n=f'{ds}_{arm}_{seed}';r=f/'runs'/n
   v=read(r/'selection.json');assert v==s[n]
   t=read(r/'test.json');assert t['name']==n and t['n']==len(ids) and t['best_sha']==v['best_sha']
   for k in ('best','initial','last'):assert sha(r/(k+'.pt'))==v[k+'_sha']
   hist=[json.loads(l) for l in (r/'history.jsonl').read_text().splitlines()]
   assert len(hist)==24 and [h['step'] for h in hist]==list(range(cfg['val_every'],cfg['steps']+1,cfg['val_every']))
   assert np.isfinite([x for h in hist for x in h['all_step_losses']]).sum()==cfg['steps']
   best=max(hist,key=lambda h:h['val']);assert (best['val'],best['step'])==(v['validation'],v['best_step'])
   with np.load(r/'order.npz') as order:
    assert hashlib.sha256(order['order'].tobytes()+order['dihedral'].tobytes()).hexdigest()==v['order']
   baseline=read(P('newseeds/selection_frozen.json'))[ds+'_U_'+str(seed)]
   assert (v['order'],v['common'])==(baseline['order'],baseline['common'])
   import torch
   def load(p):return torch.load(p,weights_only=True,map_location='cpu')
   a1=load(r/'initial.pt');a2=load(P('newseeds/runs')/baseline['name']/'initial.pt')
   assert all(torch.equal(a1[k],a2[k]) for k in a2)
   assert all(k.startswith('support.') for k in set(a1)-set(a2))
   assert v['params']==14241281+65*int(arm not in ['Local','U'])
   pair.add((v['common'],v['order']))
   xkey=dict(net='R18',ds=ds,seed=seed,arm=arm)
   done.append(dict(**xkey,**v,clean=t['clean'],shadow=t['shadow'],testseconds=t['seconds']))
   files.extend([r/'history.jsonl',r/'selection.json',r/'test.json',r/'order.npz'])
   for stage in ('clean','shadow'):
    folder=r/stage;idx=read(folder/'index.json');files.append(folder/'index.json')
    assert len(idx['files'])==len(ids)+1 and all(sha(folder/k)==h for k,h in idx['files'].items())
    with np.load(folder/'pred.npz') as v2:
     assert v2['ids'].tolist()==ids
     probs=v2['prob'];ct=v2['counts']
    assert probs.dtype==np.float32 and probs.shape==gt.shape and np.isfinite(probs).all() and 0<=probs.min() and probs.max()<=1
    hats=np.stack([np.array(Image.open(folder/(i+'.png')))>127 for i in ids])
    mismatch=hats!=(probs>.5)
    assert (np.abs(probs[mismatch]-.5)<1e-6).all();near+=int(mismatch.sum())
    if group=='res' and seed==1234 and stage=='clean' and arm in ('U','I','S','IS'):shots[arm]=hats
    for i,key in enumerate(ids):
     rows.append(score(dict(**xkey,stage=stage,id=key,flag=int(key in m['flagged'])),hats[i],gt[i],ct[i]))
    tr+=len(ids)
    assert abs(np.mean([b['F1'] for b in rows[-len(ids):]])-t[stage])<1e-12 and t[stage]==idx['macro_F1']
    if stage=='clean':
     bins=np.searchsorted(np.linspace(0,1,101),probs.ravel(),side='left')
     h0=np.bincount(bins[~gt.ravel()],minlength=101);h1=np.bincount(bins[gt.ravel()],minlength=101)
     fp=h0.sum()-h0.cumsum();tp=h1.sum()-h1.cumsum()
     for k in range(101):pr.append(dict(**xkey,threshold=k/100,tp=int(tp[k]),fp=int(fp[k]),fn=int(h1.sum()-tp[k])))
  assert len(pair)==1
 if group=='res':np.savez_compressed(out/(ds+'.npz'),**shots)
 print(group,ds,len(done),tr,flush=True)
assert len(s)==len(done)
write('metrics',rows);write('runs',done);write('pr',pr)
(out/'verified.json').write_text(json.dumps(dict(group=group,runs=len(s),probability_mask_pairs=tr,near_threshold_disagreements=near,hashes_checked=True,three_weight_hashes_per_run=True,confusion_recomputed=True)))
if group=='plain':
 a=read(P('../../provenance/aebis_ablation_20261216/manifest.json'))
 (out/'aebis.json').write_text(json.dumps({k:a[k] for k in ('similarity_rule','very_similar_cross_split','annotation','blank_masks_after_resize','validation_id_blocks','archive_sha256')},indent=2))
files.extend(list((f/'logs').glob('*'))+[f/i for i in ('pipeline.exitcode','events.jsonl','resources.jsonl','pipeline.log','selection_frozen.json')])
if group=='plain':files.extend(P(k) for k in ('controls_registered.log','prepare.log','prepare2.log','watch.log','watch.exit'))
with zipfile.ZipFile(out.with_suffix('.zip'),'x',8) as z:
 for k in files:z.write(k,'logs/'+str(k))
 for k in out.iterdir():z.write(k,k.name)
print(sha(out.with_suffix('.zip')),flush=True)
