"""Extend the six original reference scenes. Run from the repo root."""
import sys,os,json,time
from pathlib import Path
sys.path.insert(0,'heritage')
import model
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).parent
cfg=json.loads((here/'crops.json').read_text())
model.cfg.update(cfg)
base=model.basis
def basis(k):
 c,w,r=base(k)
 up=np.array(cfg[k].get('up',[0,0,1]))
 a=Rotation.align_vectors([[0,0,1]],[up])[0].as_matrix()
 return a.T@c,w,r@a
model.basis=basis
import atlas,preview,assets,cut,cv2
from cloud import D,N,archive
cv2.setNumThreads(2)
for s in sys.argv[1:]:
 name=cfg[s]['name']
 if not (N/archive(s).stem/'meta.json').exists():
  raise RuntimeError('Waiting for reconstruction '+s)
 if not os.environ.get('REUSE'):
  p,c,n=model.surface(s)
  # Ground-only capture can leave the upper silhouette open. Close on
  # the measured eave plane and treat the cut as an untextured section.
  if s in ('poli','bulg'):
   xx,yy=np.meshgrid(np.arange(-1.66,1.67,.013),np.arange(-1.66,1.67,.013))
   roof=(abs(xx)<.678)&(yy> -1.094)&(yy<.796) if s=='poli' else yy>.658
   zz=1.108 if s=='poli' else .931
   cap=np.stack([xx[roof],yy[roof],np.full(roof.sum(),zz)],1)
   keep=p[:,2]<zz
   if s=='poli':keep&=((p[:,1]>-1.21)&(abs(p[:,0])<.80))|(p[:,2]<.62)
   if s=='bulg':keep&=(p[:,1]<.74)&(p[:,1]>-1.05)
   edge=(abs(xx)>1.30)|(yy<-1.0)
   if s=='poli':edge|=yy>1.25
   else:edge&=yy<.46
   low=np.stack([xx[edge],yy[edge],np.full(edge.sum(),.04)],1)
   guides=np.vstack([cap,low])
   p=np.vstack([p[keep],guides]);n=np.vstack([n[keep],np.tile([0,0,1],(len(guides),1))])
  model.compute(s,p,c,n,9)
  model.reduce(s,53000)
  atlas.parametrize(s,1984)
  atlas.bake(s,1984)
 top=cv2.resize(preview.render(s,2304),(1152,1152),interpolation=cv2.INTER_AREA)
 cv2.imwrite(str(D/(s+'top.png')),top)
 views=[top,preview.render(s,1152,25,26,4.4,.7),preview.render(s,1152,-145,31,4.4,.7)]
 cv2.imwrite(str(D/(s+'preview.jpg')),cv2.resize(np.hstack(views),(1440,480),interpolation=cv2.INTER_AREA))
 cut.cut(s,here/'records')
 assets.SCENES=[s]
 assets.out=Path('demo/CUBE_3D')
 assets.out.mkdir(exist_ok=True,parents=True)
 assets.build([s],name,False)
 print('Finished',s,flush=True)
