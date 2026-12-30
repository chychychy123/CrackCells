"""Prepare Storey & Snowball, 2026, doi:10.5281/zenodo.18458458 (CC BY 4.0)."""
from pathlib import Path
import io,numpy as np,hashlib,zipfile,json,sys
from PIL import Image
root=Path(sys.argv[1]); files=json.loads((root/'18458458.json').read_text())['files']
sha=lambda b:hashlib.sha256(b).hexdigest()
z={}
for f in files:
 k=f['key'];p=root/k
 assert p.stat().st_size==f['size'] and 'md5:'+hashlib.md5(p.read_bytes()).hexdigest()==f['checksum']
 z[k.split('_')[-1].split('.')[0]]=zipfile.ZipFile(p)
ids=['masonry_crack_%03d'%j for j in range(1,101)]
xs=[];ys=[];info=[]
for k in ids:
 a,b=[next(ff for ff in z[r].namelist() if Path(ff).name.lower()==(k+ex).lower()) for r,ex in (('images','.jpg'),('masks','_mask.png'))]
 i,j=z['images'].read(a),z['masks'].read(b)
 x=Image.open(io.BytesIO(i)).convert('L'); y=Image.open(io.BytesIO(j)).convert('L')
 assert x.size==y.size and set(v for _,v in y.getcolors())<={0,255}
 xx=np.array(x.resize((224,224),Image.Resampling.BILINEAR))
 yy=np.array(y.resize((224,224),Image.Resampling.NEAREST))>127
 xs.append(xx);ys.append(yy)
 info.append(dict(id=k,hw=x.size[::-1],image=sha(i),mask=sha(j),x=sha(xx.tobytes()),y=sha(yy.tobytes()),pixels=int(yy.sum())))
assert len(ids)==100 and min(i['pixels'] for i in info)>0
np.savez_compressed(root/'Masonry.npz',x=xs,y=ys,n=np.int32(0),ids=ids)
(root/'Masonry.json').write_text(json.dumps(dict(records=info,sha=sha((root/'Masonry.npz').read_bytes()),duplicate_images=len(ids)-len(set(i['x'] for i in info))),indent=1))
print(len(ids),(root/'Masonry.npz').stat().st_size,sha((root/'Masonry.npz').read_bytes()),len(set(i['x'] for i in info)))
