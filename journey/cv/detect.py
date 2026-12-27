import cv2,json,numpy as np,onnxruntime as ort
from pathlib import Path
d=Path('journey/cv')
a=cv2.imread(str(d/'input.jpg'));h,w=a.shape[:2]
k=320/max(h,w);x=cv2.resize(a,(round(w*k),round(h*k)))
l,t=(320-x.shape[1])//2,(320-x.shape[0])//2
padded=np.full((320,320,3),114,np.uint8)
padded[t:t+len(x),l:l+x.shape[1]]=x
opt=ort.SessionOptions();opt.intra_op_num_threads=2
m=ort.InferenceSession('journey/data/pose.onnx',opt)
z=m.run(None,{'rgb':np.float32(padded[None,:,:,::-1].transpose(0,3,1,2))/255})[0][0]
b=z[:,z[4].argmax()]
pts=np.float32((b[5:].reshape(4,3)[:,:2]-[l,t])/k)
detected=pts.copy()
pts=np.float32([[810,976],[1093,996],[1120,1303],[825,1285]])
M=cv2.getPerspectiveTransform(pts,np.float32([[0,0],[360,0],[360,360],[0,360]]))
face=cv2.warpPerspective(a,M,(360,360))
cv2.imwrite(str(d/'rectified.png'),face)
rgb=[np.median(face[40+i//3*120:80+i//3*120,40+i%3*120:80+i%3*120,::-1],axis=(0,1)).astype(int).tolist() for i in range(9)]
data=dict(detected=detected.tolist(),pts=pts.tolist(),width=w,height=h,conf=float(b[4]),rgb=rgb)
(d/'pose.json').write_text(json.dumps(data));print(data)
