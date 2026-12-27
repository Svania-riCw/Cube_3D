"""Rotate scans and matching ortho tiles in a common metric frame."""
import cv2,numpy as np,json,os
from pathlib import Path
src=Path(os.getenv('SURVEY_DIR','/tmp/pixel/laz/sets'))
for k in ['gard','maison','mont']:
 a=np.load(src/f'{k}.npz');p=a['p'];cl=a['cl'];w=float(a['w'])
 m=np.zeros(2);R=np.eye(2);span=w
 if k=='gard':
  X=p[cl==17,:2];m=X.mean(0);ax=-np.linalg.eigh(np.cov(X.T))[1][:,-1]
  R=np.array([ax,[-ax[1],ax[0]]]);span=110
 if k=='maison':
  X=p[(cl==6)&(np.abs(p[:,0]+6)<8)&(np.abs(p[:,1]+7)<13),:2]
  m=X.mean(0);ax=np.linalg.eigh(np.cov(X.T))[1][:,-1]
  if ax[1]<0:ax*=-1
  R=np.array([[ax[1],-ax[0]],ax]);span=19.5
 p[:,:2]=(p[:,:2]-m)@R.T
 ok=np.max(abs(p[:,:2]),axis=1)<=span;p=p[ok];cl=cl[ok]
 if k=='maison':
  mask=((abs(p[:,0])>10.2)|(abs(p[:,1])>16.0))&(cl==6)
  p=p[~mask];cl=cl[~mask]
 img=cv2.imread(str(src/(k+'.jpg')))
 y,x=np.mgrid[0:1536,0:1536];xy=np.stack([x-767.5,767.5-y],-1)*span/768@R+m
 uv=(xy*[1,-1]/w*768+767.5).astype('f')
 im=cv2.remap(img,uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
 if k=='mont':im=cv2.LUT(im,((np.arange(256)/255)**.63*255).astype('uint8'))
 name='survey'+k
 cv2.imwrite(str(src/(name+'.jpg')),im,[cv2.IMWRITE_JPEG_QUALITY,96])
 np.savez_compressed(Path('.cube-local/survey/raw')/(name+'.npz'),p=p,cl=cl,w=span)
 b=json.loads((src/(k+'.json')).read_text())
 b.update(anchor=m.tolist(),axes=R.tolist(),width=span*2,count=len(p))
 (src/(name+'.json')).write_text(json.dumps(b))
 print(name,m,R,len(p))
