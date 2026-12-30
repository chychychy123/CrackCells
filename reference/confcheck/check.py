from pathlib import Path
import sys,os,csv,zipfile,hashlib,json
import numpy as np
base=Path(__file__).resolve().parent
wd=base.parent
r=base/'files'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with zipfile.ZipFile(base/'records.zip') as z:
 assert z.testzip() is None
 assert all((r/n).resolve().is_relative_to(r.resolve()) for n in z.namelist())
 z.extractall(r)
for l in [base/'cpu.log',r/'log',r/'measure.log']:
 for txt in l.read_text().splitlines():
  if '  confcheck/' in txt or '  code/' in txt:
   h,path=txt.split()
   p=wd/path
   if path.startswith('code/'):p=wd/'recheck'/path
   if not p.exists():p=r/Path(path).name
   assert sha(p)==h,(p,h)
assert [int(i.read_text()) for i in (base/'cpu.exit',r/'exitcode',r/'check.exit')]==[0,0,1]
def read(file):
 with file.open() as f:return list(csv.DictReader(f))
def put(file,rows):
 with (base/file).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
out=[];allv=read(r/'summary.csv')
per=read(r/'per.csv');sums=read(r/'counts.csv')
old=read(wd/'recheck/tables/long_models.csv')
C=read(wd/'recheck/merged_r1/switch_per_seed.csv')
res=read(wd/'recheck/merged_r1/end_models.csv')
en=read(wd/'recheck/merged_r1/end_directions.csv')
ranks=read(r/'ranks.csv')
matches=lambda a,d,arm,seed:a.get('dataset',a.get('source'))==d and a['arm']==arm and int(a['seed'])==seed
avg=lambda t,q:np.mean([float(x[q]) for x in t])
for v in allv:
 d,a,s=v['dataset'],v['arm'],int(v['seed'])
 f=lambda x:matches(x,d,a,s)
 y=[x for x in sums if f(x)]
 i=[x for x in per if f(x)]
 assert len(i)=={'DeepCrack':237,'CrackForest':24,'CrackTree260':50}[d] and len(y)==6*len(i)
 for x in i:
  tp,fp,fn=map(int,(x['tp'],x['fp'],x['fn']))
  assert abs(2*tp/max(2*tp+fp+fn,1)-float(x['F1']))<1e-10
 vals=[]
 for k in ['enter','exit']:
  for t in ('1','2','3'):
   z=[x for x in y if x['event']==k and x['d']==t];n=avg(z,'n')
   vals.append([avg(z,'ab')/n,avg(z,'dp')/n*(1 if k=='exit' else -1)])
 assert sum(int(x['n']) for x in y)==int(v['events'])=={'DeepCrack':614172,'CrackForest':61288,'CrackTree260':170188}[d]
 np.testing.assert_allclose(np.array([float(v[h]) for h in ('F1','Q','S','MAE','flips')]),np.array([avg(i,'F1'),*np.mean(vals,0),avg(i,'MAE'),avg(i,'flips')])*100,rtol=0,atol=1e-10)
 if a!='Rnd':
  o=next(i for i in old if f(i))
  for k in ('AP','F1'):assert abs(float(o[k])*100-float(v[k]))<1e-10
  assert json.loads((wd/f'recheck/runs/long_{d}_{a}_{s}/complete.json').read_text())['files']['last.pt']==v['weight']
 else:
  x=next(i for i in [json.loads((r/f'runs/res_{d}_Rnd_{s}/complete.json').read_text())] if i)
  assert x['steps']==720 and x['files']['last.pt']==v['weight']
  for j in ('history.jsonl','phases.npy','order.npz'):
   assert sha(r/f'runs/res_{d}_Rnd_{s}'/j)==x['files'][j]
  for m in ('D0','J0'):
   pair=json.loads((wd/f'CrackCells/halfcell/runs/{d}_{m}_{s}/complete.json').read_text())
   assert pair['common']==v['init'] and pair['order']==v['order']
for d in ('DeepCrack','CrackForest','CrackTree260'):
 for s in (1240,1241,1242):
  for a in ('J0','D0','Rnd'):
   cond=lambda x:matches(x,d,a,s)
   span=float(next(x for x in ranks if cond(x))['span'])
   if a!='Rnd':
    l=next(i for i in res if cond(i) and i['target']==d)
    tr=[i for i in en if cond(i)]
    c=next(i for i in C if cond(i) and i['metric']=='mae')
    row=dict(F1=100*float(l['F1']),AP=100*float(l['AP']),Q=(float(c['enter'])+float(c['exit']))/2,S=float(next(i for i in C if cond(i) and i['metric']=='prob')['effect']),MAE=avg(tr,'MAE')*100,flips=avg(tr,'flips')*100)
   else:
    z=next(i for i in allv if cond(i))
    row={k:float(z[k]) for k in ('F1','AP','Q','S','MAE','flips')}
   out.append(dict(dataset=d,steps=720,arm=a,seed=s,**row,rankspan=span))
  if d=='CrackTree260' or s==1240:
   for a in ('J0','D0'):
    z=next(x for x in allv if matches(x,d,a,s))
    out.append(dict(dataset=d,steps=1440,arm=a,seed=s,**{k:float(z[k]) for k in row},rankspan=''))
put('combined.csv',out)
means=[]
for d,t,a in dict.fromkeys((i['dataset'],i['steps'],i['arm']) for i in out):
 v=[i for i in out if (i['dataset'],i['steps'],i['arm'])==(d,t,a)]
 means.append(dict(dataset=d,steps=t,arm=a,n=len(v),**{k:avg(v,k) for k in out[0] if k not in ('dataset','steps','arm','seed') and v[0][k]!=''}))
 print(d,t,a,len(v),[round(float(m),4) for m in list(means[-1].values())[4:]])
put('means.csv',means)
tim=read(r/'timing.csv')
times=[]
for a in ('Joint','Distance','Phase','Full','Random'):
 u=[float(i['ms_per_batch']) for i in tim if i['name']==a]
 assert len(u)==30
 l,m,h=np.percentile(u,[25,50,75]);times.append(dict(arm=a,q25=l,median=m,q75=h));print(a,l,m,h)
put('cost.csv',times)
print('LONG Q gaps and flips', [(x['dataset'],x['seed'],round(x['Q']-y['Q'],4),round(x['flips']-y['flips'],4)) for x in out for y in out if x['arm']=='D0' and y['arm']=='J0' and x['steps']==y['steps']==1440 and x['seed']==y['seed'] and x['dataset']==y['dataset']])