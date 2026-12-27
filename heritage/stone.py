"""Tileable stone strata for artificial cross sections only."""
import numpy as np
import cv2
def section():
 rng=np.random.default_rng(287)
 W,H=512,1024
 x,y=np.meshgrid(np.arange(W),np.arange(H))
 def field(n,m):
  a=rng.normal(0,1,(m,n)).astype('f')
  return cv2.remap(a,(x*n/W).astype('f'),(y*m/H).astype('f'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 z=y+field(3,8)*3.9+field(7,18)*1.3+field(19,23)*.47
 a=field(4,60)*4+field(8,90)*3.3+field(20,180)*3+field(52,170)*3+field(64,64)*4
 for i in [1,2,3,5,7]:
  a+=np.sin(z*(.076+i*.068)+.6*i)*2
 a+=rng.normal(0,5,a.shape)
 rgb=np.stack([a*1.04+85,a+76,a*.93+64],-1)
 rgb+=(z%67<2)[:,:,None]*[12,10,7]
 rgb+=(z%93<1)[:,:,None]*[19,16,10]
 rgb[y<32]*=.55
 rgb[(y>=12)&(y<=16)]=[202,164,98]
 return cv2.imencode('.jpg',rgb.clip(0,255).astype('uint8')[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes()
