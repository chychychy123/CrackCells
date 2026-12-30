import numpy as np,zipfile,sys,json,io,hashlib
from pathlib import Path
from PIL import Image,__version__
p=Path('independent/road.zip')
assert __version__=='11.1.0',__version__
def h(b):return hashlib.sha256(b).hexdigest()
z=zipfile.ZipFile(p)
ids=sorted(Path(name).stem for name in z.namelist() if name.startswith('test/images/') and name.endswith('.jpg'))
assert len(ids)==len(set(ids))==231
assert set(ids)=={Path(name).stem for name in z.namelist() if name.startswith('test/masks/') and name.endswith('.png')}
a=[];b=[];rows=[]
for i in ids:
 u=z.read('test/images/'+i+'.jpg');v=z.read('test/masks/'+i+'.png')
 with Image.open(io.BytesIO(u)) as f:
  w=f.size
  x=np.array(f.convert('L').resize((224,224),Image.Resampling.BILINEAR))
 with Image.open(io.BytesIO(v)) as f:
  assert w==f.size,(w,f.size)
  g=f.convert('L');vals=np.unique(g).tolist();assert max(vals) in (0,1,255), (i,vals[:20])
  y=np.array(g.resize((224,224),Image.Resampling.NEAREST))>(0 if max(vals)<=1 else 127)
 rows.append(dict(image=h(u),mask=h(v),id=i,size=w,levels=vals,x=h(x.tobytes()),y=h(y.tobytes()),count=int(y.sum())))
 a.append(x);b.append(y)
print('Exact duplicate count',len(ids)-len(set(r['x'] for r in rows)), 'empty',sum(r['count']==0 for r in rows))
np.savez_compressed('road.npz',ids=ids,x=a,y=b)
Path('road.json').write_text(json.dumps(dict(sha=h(Path('road.npz').read_bytes()),manifest=rows,doi='10.5281/zenodo.20040434',md5='4b530eba05708a195355a0064e520db4'),indent=1))
print(Path('road.npz').stat().st_size)
