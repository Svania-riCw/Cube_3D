"""Choose sharp front-facing photos from the original camera recording using YOLO keypoints."""
import json,os
import cv2
import numpy as np
from pathlib import Path
from track_cube_video import candidates,ort
from fuse_cube_video import calibrated_cells
cv2.setNumThreads(1)
path=Path(os.environ['MIRROR_WORK'])/'shots'
path.mkdir(exist_ok=True,parents=True)
opt=ort.SessionOptions();opt.intra_op_num_threads=2
net=ort.InferenceSession('journey/data/pose.onnx',opt,providers=['CPUExecutionProvider'])
cap=cv2.VideoCapture("real1.mp4")
assert cap.isOpened()
best={}
for i in range(0,750):
 if not cap.grab():break
 if i%3:continue
 _,frame=cap.retrieve()
 rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
 for c,r,q in candidates(net,rgb):
  if c<.45 or r<.77:continue
  dest=np.float32([[0,0],[383,0],[383,383],[0,383]])
  patch=cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(q,dest),(384,384))
  pred=calibrated_cells(cv2.resize(patch,(96,96))[None])[0]
  face=int(pred[4].argmax())
  if pred[4,face]<.3:continue
  quality=c*r*pred.max(1).mean()*cv2.contourArea(q)**.3*cv2.Laplacian(patch,cv2.CV_64F).var()**.2
  if face in best and quality<best[face][0]:continue
  bounds=cv2.boundingRect(q)
  side=max(480,int(max(bounds[2:])*1.45))
  x,y=np.clip(np.int32(q.mean(0)-side*.5),0,[1280-side,720-side])
  crop=frame[y:y+side,x:x+side]
  cv2.imwrite(str(path/f'shot{face}.jpg'),crop,[1,97])
  cv2.imwrite(str(path/f'patch{face}.jpg'),patch[:,:,::-1],[1,97])
  best[face]=quality,dict(k=face,frame=i,q=((q-[x,y])/side).tolist(),conf=c)
print('photos',[(i,b[1]['frame']) for i,b in best.items()])
assert len(best)==6
(path/'photos.json').write_text(json.dumps([best[j][1] for j in range(6)]))
