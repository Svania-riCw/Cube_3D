"""Portable geometry samples for the offline point cloud inspector."""
from cut import *
for s in sys.argv[1:] or SCENES:
 a=np.load(D/(s+'crop.npz'));p,c=a['xyz'],a['colors']
 k=(abs(p[:,:2]).max(1)<1.5)&(p[:,2]>-.086)
 idx=np.random.default_rng(510).choice(np.flatnonzero(k),min(138000,k.sum()),replace=False)
 p=p[idx];c=c[idx]
 if s=='det':p[:,:2]*=-1
 p[:,2]+=.088
 assert abs(p).max()<3
 b=np.ascontiguousarray(np.round(p*10000),dtype='<i2').tobytes()+c.tobytes()
 Path('heritage/data/'+s+'.bin').write_bytes(b)
