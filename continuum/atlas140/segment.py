"""Segment the reference view to reject sky and distinguish foreground from terrain."""
from pathlib import Path
import os,sys,torch,json,numpy as np,cv2
from transformers import SegformerConfig,SegformerForSemanticSegmentation
base=Path('.cube-local/atlas140');device='cuda:1'
dst=Path.home()/'cube_relief_runs/atlas140-seg';dst.mkdir(exist_ok=True)
torch.set_num_threads(3);cv2.setNumThreads(1)
net=SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(str(base/'segment')))
state=torch.load(base/'segment/pytorch_model.bin',map_location='cpu',weights_only=True)
net.load_state_dict(state,strict=True);net=net.eval().to(device)
ids=list(json.load(open('continuum/atlas140/views.json')))
with torch.inference_mode():
 for j in range(0,len(ids),8):
  batch=ids[j:j+8];images=[]
  for i in batch:
   folder=base/'input'/i
   key=json.loads((folder/'index.json').read_text())['files'][0]
   im=cv2.imread(str(folder/(key+'.jpg')));images.append(cv2.resize(im,(640,640))[:,:,::-1])
  x=torch.from_numpy(np.stack(images)).float().to(device)/255.
  x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
  labels=torch.nn.functional.interpolate(net(x.permute(0,3,1,2)).logits,size=(640,640),mode='bilinear',align_corners=False).argmax(1).byte().cpu().numpy()
  for i,img in zip(batch,labels):cv2.imwrite(str(dst/(i+'.png')),img)
  print(j,batch,flush=True)
