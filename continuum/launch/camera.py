"""Re-decode the VLM replay once. Never alter frames used by the model."""
from pathlib import Path
import os,sys,subprocess
import cv2,numpy as np
cv2.setNumThreads(3)
out=Path(os.environ['MIRROR_WORK'])/'camera'
out.mkdir(exist_ok=True)
ff=os.getenv('FFMPEG','.cube-local/packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2')
cmd=[ff,'-nostdin','-v','error','-threads','2','-ss','0','-i',sys.argv[1],'-filter_threads','2','-vf',"fps=24,crop=448:448:'266-2*clip((t-2.675)/1.1,0,1)':105",'-frames:v','144','-f','rawvideo','-pix_fmt','bgr24','-']
# Lift shadow detail in the backlit region and suppress compression noise.
tone=np.interp(np.arange(256),[0,8,23,55,90,155,210,255],[3,9,33,87,132,188,228,250]).astype('uint8')
with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
 for i in range(144):
  im=np.frombuffer(proc.stdout.read(448*448*3),np.uint8).reshape(448,448,3)
  clean=cv2.fastNlMeansDenoisingColored(im,None,7,9,7,13)
  clean=cv2.LUT(clean,tone)
  yuv=cv2.cvtColor(clean,cv2.COLOR_BGR2YCrCb).astype(np.float32)
  y=yuv[:,:,0]
  # Luminance-only detail enhancement with a limiter to avoid ringing on sticker edges.
  y+=np.clip(.55*(y-cv2.GaussianBlur(y,(0,0),1.2))+.25*(y-cv2.GaussianBlur(y,(0,0),3.1)),-13,13)
  yuv[:,:,1:]=128+1.19*(yuv[:,:,1:]-128)
  clean=cv2.cvtColor(np.uint8(np.clip(yuv,0,255)),cv2.COLOR_YCrCb2BGR)
  # Soft mask on the far right, outside the main subject.
  mask=np.clip((np.arange(448)/448-.815)/.063,0,1).astype(np.float32)[None,:,None]
  clean=np.uint8(clean*(1-mask)+cv2.GaussianBlur(clean,(0,0),13)*mask)
  img=cv2.resize(clean,(760,760),interpolation=cv2.INTER_LANCZOS4)
  assert cv2.imwrite(str(out/f'{i:04}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,97])
 assert proc.wait()==0
