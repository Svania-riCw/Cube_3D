"""Prepare the four aligned galleries with the project's local depth model."""
from pathlib import Path
import cv2,numpy as np,sys,json
sys.path.insert(0,'src')
from picture_relief import key,CACHE,height_field,predict_depth
from picture_cube_solver import load_face_set
dest=Path('continuum/assets')
for name in ['edo','art','photo','bridge']:
 if name=='bridge':
  def cropped(i):
   im=cv2.imread(f'journey/data/view{i}.jpg');h,w=im.shape[:2];x=(w-h)//2
   return cv2.resize(im[:,x:x+h,::-1],(1152,1152),interpolation=cv2.INTER_AREA)
  imgs=[cropped(k) for k in [0,1,3,2,4,5]]
 else:
  ims=load_face_set(str(CACHE.parent/name),1152 if name=='edo' else 576)
  imgs=[ims[f] for f in 'URFDLB']
 for i,rgb in enumerate(imgs):
  path=CACHE/(key(rgb)+'.png')
  target=dest/f'{name}{i}.png'
  if path.is_file():target.write_bytes(path.read_bytes())
  elif name=='bridge' and i==2:target.write_bytes(Path('journey/cv/bridge-depth.png').read_bytes())
  elif not target.is_file():assert cv2.imwrite(str(target),height_field(rgb,predict_depth([rgb])[0]))
  print(target.name,target.stat().st_size,flush=True)
