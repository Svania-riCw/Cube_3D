from pathlib import Path
import glob,zipfile,sys,os,json
import numpy as np
import cv2
from plyfile import PlyData
D=Path(os.environ.get('ARCHIVE_DIR','/tmp/heritage'))
N=Path(os.environ.get('CLOUD_ROOT','.cube-local/heritage/clouds'))
def archive(short):
 return next(D.glob(short+'*.zip'))
def data(short,sparse=False):
 z=archive(short); n=z.stem
 if sparse:
  file=D/(short+'.sparse.ply')
  if not file.exists():file.write_bytes(zipfile.ZipFile(z).read(n+'/sparse_pc.ply'))
 else:file=N/n/'fused.ply'
 a=PlyData.read(file)['vertex']
 get=lambda keys:np.stack([a[k] for k in keys],1)
 return get('xyz'),get(['red','green','blue']),get(['nx','ny','nz']) if 'nx' in a.data.dtype.names else None
def look(p,c,fn,lim=None,side=680,grid=True):
 if len(p)>2200000:
  pick=np.random.default_rng(1703).choice(len(p),2100000,replace=False)
  p,c=p[pick],c[pick]
 a,b=np.percentile(p,[1,99],0)
 center=(a+b)/2;size=max(b-a)*1.03
 if lim is not None:center,size=np.array(lim[:3]),lim[3]
 print(fn, 'center',center,'width',round(size,3),'range',a,b,flush=True)
 views=[]
 for j,M in enumerate([np.eye(3),np.array([[1,0,0],[0,0,1],[0,-1,0]])]):
  xyz=(p-center)@M.T; s=side/size
  x,y,z=xyz.T
  i=np.rint(side*.5+x*s).astype(int);k=np.rint(side*.5-y*s).astype(int)
  keep=np.flatnonzero((i>=0)&(i<side)&(k>=0)&(k<side))
  idx=keep[np.argsort(z[keep])]
  out=np.zeros((side,side,3),np.uint8);out[k[idx],i[idx]]=c[idx,::-1]
  if len(p)<1200000:out=cv2.dilate(out,np.ones((2,2),np.uint8))
  if grid:
   for r in range(0,side,side//10):
    out[:,r,:]=[91,91,91];out[r,:,:]=[91,91,91]
    cv2.putText(out,'%.2f'%(center[0]+size*(r/side-.5)),(r+1,22),0,.43,(3,204,244),1,16)
    cv2.putText(out,'%.2f'%(center[1+j]+size*(.5-r/side)),(1,r-2),0,.43,(3,204,244),1,16)
  views.append(out)
 cv2.imwrite(str(fn),np.hstack(views))
if __name__=='__main__':
 for short in sys.argv[1:]:
  a,c,n=data(short,True)
  look(a,c,D/(short+'.jpg'),side=530)
