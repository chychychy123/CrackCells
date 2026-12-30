"""Usage: python prepare.py PATH_TO_CRACKCELLS PATH_TO_EXTRACTED OUT. Pillow==11.1.0. No test images read."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from PIL import Image
m,p,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
for name in ('CrackForest','CrackTree260','DeepCrack'):
 manifest=m/(name+'.json')
 rec=read(m/'index.json')[name]
 assert sha(manifest.read_bytes())==rec['inputs'][manifest.name]
 rows=read(manifest)['files']; sub=rec['train']+rec['val']; n=len(rec['train'])
 def get(i,k):
  a=rows[i]
  assert a['selection_split']==('train' if i in rec['train'] else 'val')
  f=p/a[k].split('/extracted/')[-1]
  assert sha(f.read_bytes())==a[k+'_sha256']
  with Image.open(f) as j:return np.array(j.convert('L').resize((224,224),Image.Resampling.BILINEAR if k=='image' else Image.Resampling.NEAREST))
 x=np.stack([get(i,'image') for i in sub])
 y=np.stack([get(i,'mask') for i in sub])>127
 h=lambda a:[sha(b.tobytes()) for b in a]
 assert not (set(h(x[:n])) & set(h(x[n:])))
 a=out/(name+'.npz');np.savez_compressed(a,x=x,y=y,n=np.int32(n),ids=np.array([rec['ids'][i] for i in sub]))
 print(name,len(x),n,len(set(h(y[:n]))& set(h(y[n:]))),a.stat().st_size,sha(a.read_bytes()))
 (out/(name+'.json')).write_text(json.dumps(dict(name=name,sha=sha(a.read_bytes()),manifest_sha=sha(manifest.read_bytes()),x=h(x),y=h(y),ids=[rec['ids'][i] for i in sub],n=n),indent=1))

