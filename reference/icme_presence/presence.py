"""Three shared-reference validation contrasts using saved aggregate scores only.
Run: python icme_presence/presence.py [CrackCells/halfcell]
"""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parent/'CrackCells'/'halfcell'
HASH={}
for f in ('sha.json','rank_sha.json'):
    HASH.update(json.loads((ROOT/f).read_text(encoding='utf-8-sig')))
SETS={'DeepCrack':60,'CrackForest':19,'CrackTree260':42}
SEEDS=(1240,1241,1242)
PAIRS=(('J','P'),('D','P'),('J','D'))
N,RNG=10000,20261220
A=dict(inputs={},units='percentage points',draws=N,rng=RNG,seeds=SEEDS,
       phase_max_error_pp=0.,archived_JD_max_error_pp=0.,contrast_max_error_pp=0.,
       H_difference_max_error_pp=0.,H_common_cancellation_max_pp=0.,
       criterion='strict minimum over all 16 offsets per seed-origin comparison')
def require(x,note):
    if not x:raise ValueError(note)
def check(name):
    p=ROOT/name
    v=hashlib.sha256(p.read_bytes()).hexdigest()
    require(v==HASH[name],name);A['inputs'][name]=v
    return p
def read(name):
    with check(name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write(name,rows):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        cw=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        cw.writeheader();cw.writerows(rows)
def compare(k,x,y):
    diff=float(np.max(np.abs(x-y)))
    require(diff<1e-10,k);A[k]=max(A[k],diff)
def summarize(C):
    g0=C[0,...,0]-C[0,...,1]
    gb=C[1,...,1]-C[1,...,0]
    return np.stack((g0,gb,(g0+gb)/2),axis=-1)
def rate(v,den,w):
    q=v/den
    return 100*((q[...,0]-q[...,1])@w)
phase={(r['dataset'],int(r['seed']),r['contrast'],4*int(r['r'])+int(r['c'])):r
       for r in read('results_r1/phase.csv')}
archived={(r['dataset'],r['metric'],int(r['seed']),int(r['origin'])):
          np.array([float(r['C'+str(i)]) for i in range(16)])
          for r in read('results_r1_ranks/effects.csv')}
require(len(phase)==864 and len(archived)==36,'archived row count')
results=[];single=[];full=[]
for ds,n in SETS.items():
    rng=np.random.default_rng(RNG)
    ss=rng.multinomial(3,np.full(3,1/3),size=N)/3
    im=rng.multinomial(n,np.full(n,1/n),size=N).astype(float)
    cross=(ss[:,:,None]*im[:,None,:]).reshape(N,3*n)
    with np.load(check('results_r1_ranks/'+ds+'.npz'),allow_pickle=False) as z:
        ids=z['ids'].tolist()
        pop=z['pop'].astype(float);w=z['freq']
        require(len(ids)==len(set(ids))==n and pop.min()>0 and pop.shape==(n,16,3,2),ds)
        np.testing.assert_allclose(pop[:,0].sum((0,2))/pop[:,0].sum(),w,atol=1e-14)
        den=(im@pop[:,[0,10]].reshape(n,-1)).reshape(N,2,3,2)
        for met in ('T','R'):
            cache={}
            for k in ('P','J0','J2','D0','D2'):
                v=np.stack([z[met+k+'_'+str(s)] for s in SEEDS]).astype(float)
                require(np.all((v>=0)&(v<=pop[None]+1e-9)),k)
                np.testing.assert_allclose(v.sum(-1)-v[:,:,:1].sum(-1),0,atol=1e-8)
                cache[k]=v
            surfaces={};est={};boots={}
            for x,y in PAIRS:
                xy=x+'-'+y
                base=dict(dataset=ds,metric=met,comparison=xy)
                C=np.empty((2,3,16)); boot=np.empty((2,N,2))
                no_ref=np.empty((2,3,2))
                hit=np.zeros((2,3),int)
                for j,a in enumerate((0,2)):
                    idx=5*a
                    xx=x+str(a);yy='P' if y=='P' else y+str(a)
                    delta=cache[xx]-cache[yy]
                    C[j]=rate(delta.sum(1),pop.sum(0),w)
                    no_ref[j]=rate(cache[xx].sum(1),pop.sum(0),w)[:,[0,10]]
                    num=(cross@delta[:,:,[0,10]].reshape(n*3,-1)).reshape(N,2,3,2)
                    boot[j]=rate(num,den,w)
                    for i,seed in enumerate(SEEDS):
                        c=C[j,i]
                        margin=np.delete(c,idx).min()-c[idx]
                        hit[j,i]=int(margin>0)
                        full.append(dict(**base,seed=seed,origin=a,strict=hit[j,i],margin_pp=margin,
                                         **{f'C{b}':v for b,v in enumerate(c)}))
                        if met=='T':
                            rows=[phase.pop((ds,seed,xx+'-'+yy,t)) for t in range(16)]
                            compare('phase_max_error_pp',c,np.array([float(r['C_pp'])for r in rows]))
                            require(hit[j,i]==int(rows[idx]['strict_min']),base)
                        if xy=='J-D':
                            compare('archived_JD_max_error_pp',c,archived.pop((ds,met,seed,a)))
                v=summarize(C[:,:,[0,10]]); u=summarize(boot)
                if y=='P':
                    compare('H_common_cancellation_max_pp',v[:,2],summarize(no_ref)[:,2])
                surfaces[xy]=C;est[xy]=v;boots[xy]=u
                low,high=np.percentile(u,[2.5,97.5],axis=0)
                report=dict(**base,images=n,strict0=hit[0].sum(),strict2=hit[1].sum(),
                            strict=hit.sum(),trials=6,seeds_both_negative=int((v[:,:2]<0).all(1).sum()))
                for t,k in enumerate(('G0','G2','H')):
                    report[k]=v[:,t].mean()
                    report[k+'_lo']=low[t];report[k+'_hi']=high[t]
                    for i,seed in enumerate(SEEDS):report[k+'_'+str(seed)]=v[i,t]
                results.append(report)
                for i,seed in enumerate(SEEDS):
                    single.append(dict(**base,seed=seed,G0=v[i,0],G2=v[i,1],H=v[i,2],
                                      strict0=hit[0,i],strict2=hit[1,i]))
                print(ds,met,xy,' '.join(f'{report[k]:.5f}' for k in
                      ('G0','G2','H','H_lo','H_hi')),report['strict'],report['seeds_both_negative'])
            for proto,err in ((surfaces,'contrast_max_error_pp'),(est,'H_difference_max_error_pp'),
                              (boots,'H_difference_max_error_pp')):
                compare(err,proto['J-P']-proto['D-P'],proto['J-D'])
require(not phase and not archived,'leftover references')
A['strict_totals']={m+'_'+p:sum(int(r['strict']) for r in results if r['metric']==m and r['comparison']==p)
                    for m in ('T','R') for p in ('J-P','D-P','J-D')}
print(A['strict_totals'])
write('presence_summary.csv',results)
write('presence_by_seed.csv',single)
write('presence_surfaces.csv',full)
(HERE/'checks.json').write_text(json.dumps(A,indent=2)+'\n',encoding='utf-8')

