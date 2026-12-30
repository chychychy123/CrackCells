"""From the Rossini et al. zip, val/images and val/masks only. Output next to script."""
import numpy as np,zipfile,json,io,hashlib
from pathlib import Path
from PIL import Image,__version__
d=Path(__file__).resolve().parent
p=d.parent/'independent'/'road.zip'
md=hashlib.md5()
with p.open('rb') as f:
 for t in iter(lambda:f.read(4096*256),b''):md.update(t)
assert md.hexdigest()=='4b530eba05708a195355a0064e520db4'
z=zipfile.ZipFile(p)
def h(b):return hashlib.sha256(b).hexdigest()
ids=sorted(Path(name).stem for name in z.namelist() if name.startswith('val/images/') and name.endswith('.jpg'))
assert len(ids)==len(set(ids))==498
assert set(ids)=={Path(name).stem for name in z.namelist() if name.startswith('val/masks/') and name.endswith('.png')}
a=[];b=[];rows=[]
for i in ids:
 u=z.read('val/images/'+i+'.jpg');v=z.read('val/masks/'+i+'.png')
 with Image.open(io.BytesIO(u)) as f:
  w=f.size
  x=np.array(f.convert('L').resize((224,224),Image.Resampling.BILINEAR))
 with Image.open(io.BytesIO(v)) as f:
  assert w==f.size,(w,f.size)
  g=f.convert('L');vals=np.unique(g).tolist();assert max(vals) in (0,1,24,255), (i,vals[:20])
  y=np.array(g.resize((224,224),Image.Resampling.NEAREST))>(0 if max(vals)<=1 else 127)
 rows.append(dict(image=h(u),mask=h(v),id=i,size=w,levels=vals,x=h(x.tobytes()),y=h(y.tobytes()),count=int(y.sum())))
 a.append(x);b.append(y)
print('Exact duplicate count',len(ids)-len(set(r['x'] for r in rows)), 'empty',sum(r['count']==0 for r in rows))
np.savez_compressed(d/'paved.npz',ids=ids,x=a,y=b)
(d/'paved.json').write_text(json.dumps(dict(sha=h((d/'paved.npz').read_bytes()),manifest=rows,doi='10.5281/zenodo.20040434',pillow=__version__,md5=md.hexdigest()),indent=1))
print((d/'paved.npz').stat().st_size)
