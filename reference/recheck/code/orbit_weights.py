"""Exact average over phase-normalized training measures, optionally projected onto distance classes."""
import numpy as np
def make(y):
 y=np.asarray(y,dtype=np.bool_)
 n,h,w=y.shape; assert h==w==224
 a=np.zeros(y.shape,'d');e=np.zeros((n,16),'d');second=np.zeros(n)
 for i,j in np.ndindex(4,4):
  t,l=(-i)%4,(-j)%4
  z=np.pad(y,((0,0),(t,i),(l,j)))
  m=z.reshape(n,z.shape[1]//4,4,z.shape[2]//4,4).any((2,4)).repeat(4,1).repeat(4,2)[:,t:t+h,l:l+w]
  mass=m.sum((1,2))
  e[:,4*i+j]=mass
  assert np.all(m[y])
  a+=m/np.maximum(mass,1)[:,None,None]/16
  second+=np.divide(1,mass,out=np.zeros(n),where=mass>0)/16
 o=a*y
 reach=y
 for d in range(1,4):
  r=reach.copy();r[:,1:]|=reach[:,:-1];r[:,:-1]|=reach[:,1:]
  u=r.copy();u[:,:,1:]|=r[:,:,:-1];u[:,:,:-1]|=r[:,:,1:]
  ring=u&~reach
  sw=(ring*a).sum((1,2))
  o+=ring*(sw/np.maximum(1,ring.sum((1,2))))[:,None,None]
  assert np.max(np.abs((ring*o).sum((1,2))-sw))<1e-11
  reach=u
 assert np.all(a[~reach]==0) and np.array_equal(o[y],a[y])
 assert np.allclose(o.sum((1,2)),y.any((1,2)),atol=1e-10)
 sq=lambda a:(a*a).sum((1,2))
 err=second-sq(o)-(second-sq(a))-sq(a-o)
 assert np.max(abs(err))<1e-12
 return a,o,e,np.column_stack((second,second-sq(a),sq(a-o),sq(o)))
