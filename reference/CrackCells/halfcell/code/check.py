"""python -B code/check.py . audit.json. Independent CPU audit. No model or checkpoint deserialization."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib, json, math, re, sys
import numpy as np

SPLITS={'CrackForest':(75,19),'CrackTree260':(168,42),'DeepCrack':(240,60)}
ARMS=('B','P','J0','J2','D0','D2')
SEEDS=(1240,1241,1242)
def check(cond,*info):
    if not cond: raise ValueError(str(info))
def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for a in iter(lambda:f.read(4194304),b''): h.update(a)
    return h.hexdigest()
def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
def valid(s): return bool(re.fullmatch('[a-f0-9]{64}',s))
def data(root,ds,n,nval):
    p=root/'data'/(ds+'.npz')
    j=read(p.with_suffix('.json'))
    check(sha(p)==j['sha'],p,'hash')
    with np.load(p,allow_pickle=False) as f:
        x,y,ids=f['x'],f['y'],f['ids'].tolist()
        check(int(f['n'])==n and x.dtype==np.uint8 and y.dtype==np.bool_,p,'dtype/count')
    check(x.shape==y.shape==(n+nval,224,224) and len(set(ids))==len(ids)==len(y),p,'shape/ids')
    hx,hy=([digest(t) for t in a] for a in (x,y))
    if n:
        check(j['name']==ds and j['ids']==ids and j['n']==n and j['x']==hx and j['y']==hy,p,'manifest')
        check(not set(hx[:n]).intersection(hx[n:]),p,'fit validation overlap')
    else:
        check(ids==['masonry_crack_%03d'%i for i in range(1,101)],p,'external ids')
        check(len(set(hx))==len(ids)==len(j['records']) and j['duplicate_images']==0,p,'duplicates')
        for i,v in enumerate(j['records']):
            check((v['id'],v['x'],v['y'],v['pixels'])==(ids[i],hx[i],hy[i],int(y[i].sum())),p,i)
    return y[n:],ids[n:],set(hx),j['sha']

def prediction(p,y,ids):
    with np.load(p,allow_pickle=False) as f:
        a,ct=f['prob'],f['counts']
        check(f['ids'].tolist()==ids and a.dtype==np.float32 and a.shape==y.shape,p,'IDs/shape')
        check(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,p,'probability')
    b=a>.5
    tp=(b&y).sum(axis=(1,2)); fp=b.sum((1,2))-tp; fn=y.sum((1,2))-tp
    counts=np.stack((tp,fp,fn,224*224-tp-fp-fn),axis=1)
    check(ct.dtype.kind in 'iu' and np.array_equal(counts,ct),p,'per-image TP FP FN TN')
    values=[(2*t)/(2*t+f+m) if 2*t+f+m else 1. for t,f,m,_ in counts.tolist()]
    return dict(images=len(ids),counts=counts.sum(0).tolist(),f1=math.fsum(values)/len(ids))

def verify_order(p,n,s):
    with np.load(p,allow_pickle=False) as f: order,dihedral=f['order'],f['dihedral']
    rng=np.random.default_rng(s)
    indices=np.concatenate([rng.permutation(n) for _ in range((11520+n-1)//n)])[:11520].reshape(720,16)
    aug=rng.integers(8,size=indices.shape)
    check(np.array_equal(order,indices) and np.array_equal(dihedral,aug),p,'paired order replay')
    return hashlib.sha256(order.tobytes()+dihedral.tobytes()).hexdigest()

def history(p):
    lines=[json.loads(x) for x in p.read_text().splitlines()]
    check(len(lines)==24,p,'validation count')
    prev=0
    for i,r in enumerate(lines,1):
        v=r['all_losses'];step=i*30
        lr=1e-5+.5*(.001-1e-5)*(1+math.cos(math.pi*(step-1)/719))
        check(len(v)==30 and all(math.isfinite(x) for x in v) and r['step']==step,p,step)
        check(abs(math.fsum(v)/30-r['train_loss'])<1e-10 and abs(lr-r['lr'])<1e-14,p,'loss/lr',step)
        check(prev<=r['elapsed']<3600 and 0<=r['val']<=1,p,'elapsed/val',step)
        prev=r['elapsed']
    return lines[-1]['val']

def audit(root):
    code=root/'code'
    env=read(root/'environment.json')
    for k,h in env['source'].items():
        check(Path(k).name==k and sha(code/k)==h,k,'training source')
    for line in (code/'frozen.sha256').read_text('utf-8-sig').splitlines():
        h,k=line.split()
        check(Path(k).name==k and sha(code/k)==h,k,'frozen source')
    for k in ('exitcode','external.exitcode'):check((root/'logs'/k).read_text().strip()=='0',k)
    plan=read(code/'plan.json')
    ey,eids,eh,ehash=data(root,'Masonry',0,100)
    names={f'{ds}_{arm}_{s}' for ds in SPLITS for arm in ARMS for s in SEEDS}
    for k in ('runs','external'):
        check({p.name for p in (root/k).iterdir() if p.is_dir()}==names,k,'run set')
    rows=[];diffs=[];inputs={'Masonry':ehash}
    for ds,(n,nv) in SPLITS.items():
        p=root/'data'/(ds+'.json')
        check(sha(p)==plan[ds]['manifest_sha'] and p.stat().st_size==plan[ds]['manifest_bytes'],ds,'manifest SHA')
        y,ids,xh,inputs[ds]=data(root,ds,n,nv)
        check(not eh.intersection(xh),ds,'external overlap')
        for s in SEEDS:
            pairs=set()
            for arm in ARMS:
                name=f'{ds}_{arm}_{s}';d=root/'runs'/name;ex=root/'external'/name
                ref=read(d/'complete.json');ext=read(ex/'complete.json')
                check((ref['run'],ref['ds'],ref['seed'],ref['arm'],ref['steps'])==(name,ds,s,arm,720),name)
                check(ref['params']==14241281+65*(arm!='B') and valid(ref['common']),name,'params/hash')
                check(set(ref['files'])=={'pred.npz','order.npz','initial.pt','last.pt','history.jsonl'},name,'files')
                for k,h in ref['files'].items():
                    check(sha(d/k)==h,name,k)
                check(verify_order(d/'order.npz',n,s)==ref['order'],name,'order digest')
                pairs.add((ref['common'],ref['order']))
                end=history(d/'history.jsonl')
                val=prediction(d/'pred.npz',y,ids)
                diffs.extend([abs(val['f1']-end),abs(val['f1']-ref['terminal_val'])])
                check(max(diffs)<1e-12 and ref['seconds']>0 and ref['peak_bytes']>0,name,'terminal')
                check(ext['name']==name and ext['weight']==ref['files']['last.pt'] and ext['input']==ehash,name,'checkpoint/input')
                check(sha(ex/'pred.npz')==ext['sha'] and ext['examples']==100 and valid(ext['state_before_after']),name,'external')
                e=prediction(ex/'pred.npz',ey,eids)
                rows.append(dict(name=name,validation=val,external=e,common=ref['common'],order=ref['order'],
                    sha=ref['files'],external_sha=ext['sha'],external_state=ext['state_before_after'],
                    complete_sha=sha(d/'complete.json'),external_complete_sha=sha(ex/'complete.json')))
            check(len(pairs)==1,ds,s,'common initial state or sampling mismatch')
            print('Checked',ds,s,len(rows),flush=True)
    total_v=sum(r['validation']['images'] for r in rows);total_e=sum(r['external']['images'] for r in rows)
    check((len(rows),total_v,total_e)==(54,2178,5400),len(rows),total_v,total_e)
    return dict(passed=True,runs=54,paired_blocks=9,steps=54*720,validation_points=54*24,
        validation_predictions=total_v,external_predictions=total_e,max_validation_F1_difference=max(diffs),
        counts_order=['TP','FP','FN','TN'],input_sha=inputs,script_sha=sha(Path(__file__)),
        notes='Common initial tensor and unchanged endpoint states use producer digests. Checkpoints are file-hashed, not deserialized. External macro F1 is recomputed from saved probabilities and independently verified per-image counts.',
        records=rows)
if __name__=='__main__':
    a=audit(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x',encoding='utf-8') as f: json.dump(a,f,indent=1,allow_nan=False)
    print('Passed',a['runs'],a['validation_predictions'],a['external_predictions'],a['max_validation_F1_difference'])
