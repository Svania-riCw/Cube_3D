"""Prepare the reference photo and only geometrically overlapping views."""
from pathlib import Path
import cv2 as cv, numpy as np,os,sys,shutil,json,concurrent.futures as cf
root=Path(os.getenv('PHOTO_CACHE','/tmp/globe/images'))
out=Path('.cube-local/atlas140/input');out.mkdir(exist_ok=True,parents=True)
cv.setNumThreads(1)
def features(im):
 gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
 k,v=cv.SIFT_create(nfeatures=4200,contrastThreshold=.022).detectAndCompute(gray,None)
 if v is None:return np.empty((0,2)),None
 return np.array([a.pt for a in k],np.float32),np.sqrt(v/(1e-6+v.sum(1,keepdims=True)))
def do(q):
 i=q.name
 if not i.isdigit():return
 lead=q/'0.jpg'
 if not lead.exists():return
 a=cv.imread(str(lead));H,W=a.shape[:2];A,av=features(a)
 cand=[]
 for f in sorted(q.glob('[1-9].jpg')):
  b=cv.imread(str(f))
  if b is None:continue
  B,bv=features(b)
  if bv is None:continue
  pairs=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=65)).knnMatch(bv,av,k=2)
  good=[x for x,y in pairs if x.distance<.76*y.distance]
  if len(good)<14:continue
  x=np.float32([A[t.trainIdx] for t in good]);y=np.float32([B[t.queryIdx] for t in good])
  M,I=cv.findHomography(y,x,cv.USAC_MAGSAC,4.0,maxIters=3000)
  if M is None or I.sum()<12:continue
  fg=I.ravel()>0;xt=x[fg];yt=y[fg];h,w=b.shape[:2]
  cov=cv.contourArea(cv.convexHull(xt))/(W*H);cov2=cv.contourArea(cv.convexHull(yt))/(w*h)
  if min(cov,cov2)<.016 or I.mean()<.25:continue
  err=np.median(np.linalg.norm(xt/[W,H]-yt/[w,h],axis=1))
  if err<.012:continue
  cand.append((round(float(cov*I.sum()),3),f.stem,int(I.sum()),round(cov,3)))
 cand=sorted(cand,reverse=True)[:3]
 if i not in ('6','7','9','11','13','17','21') and len(sys.argv)>1 and sys.argv[1]=='sample':return
 keys=['0']+[a[1] for a in cand]
 info=dict(files=keys,matches=cand,urls=[(q/(k+'.url')).read_text()for k in keys])
 dest=out/i;dest.mkdir(exist_ok=True)
 for k in keys:shutil.copyfile(q/(k+'.jpg'),dest/(k+'.jpg'))
 (dest/'index.json').write_text(json.dumps(info))
 print(i,len(keys),cand,flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(5) as pool:list(pool.map(do, sorted(root.iterdir())))
