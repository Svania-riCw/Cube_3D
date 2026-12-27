"""Reproject a textured mesh into unseen calibrated cameras. Compare the crop only."""
from model import *
import ctypes as ct
def evaluate(s):
 lib=ct.CDLL(str(D/'bake.so'))
 def ptr(x):
  assert x.flags.c_contiguous
  return ct.c_void_p(x.ctypes.data)
 a=np.load(D/(s+'uv.npz'));p=a['v'];f=a['f'];uv=np.c_[a['uv'],np.zeros(len(p))].astype('f')
 tex=cv2.imread(str(D/(s+'atlas.jpg')))
 src=archive(s);z=zipfile.ZipFile(src)
 test=set(z.read(src.stem+'/splits/test.txt').decode().splitlines())
 used=set(json.loads((N/src.stem/'selected.json').read_text()))
 assert not used&test
 frames=json.loads(z.read(src.stem+'/transforms.json'))['frames']
 cen,scale,R=basis(s)
 result=[];thumb=[]
 for item in frames:
  name=Path(item['file_path']).name
  if name not in test:continue
  M=np.array(item['transform_matrix'])
  cam=R@(M[:3,3]-cen)/scale
  T=(M[:3,:3]@np.diag([1,-1,-1])).T@R.T
  K=np.array([[item['fl_x'],0,item['cx']],[0,item['fl_y'],item['cy']],[0,0,1]])
  P=(p-cam)@T.T@K.T
  if P[:,2].min()<.05:continue
  w,h=item['w']//2,item['h']//2
  points=np.ascontiguousarray(np.c_[P[:,:2]/P[:,2:]*[w/item['w'],h/item['h']]-.5,1/P[:,2]],dtype='f')
  out=np.full((h,w,3),[255,0,255],np.uint8)
  lib.preview(w,h,len(f),ptr(points),ptr(uv),ptr(f),tex.shape[1],ptr(tex),ptr(out))
  mask=(out!=[255,0,255]).any(2)
  if mask.mean()<.18:continue
  img=cv2.imdecode(np.frombuffer(z.read(src.stem+'/images/'+name),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
  img=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
  diff=(out.astype('f')-img)[mask]
  mae=float(abs(diff).mean());psnr=float(10*np.log10(255**2/np.mean(diff**2)))
  result.append(dict(view=name,coverage=float(mask.mean()),mae=mae,psnr=psnr))
  if len(thumb)<3:
   out[~mask]=34
   thumb.append(np.hstack([img,out]))
 print(s,len(result),np.median([x['mae'] for x in result]),np.median([x['psnr'] for x in result]),flush=True)
 assert result
 # Preserve each camera's aspect ratio and use neutral borders for mixed orientations.
 width=max(t.shape[1] for t in thumb)
 rows=[cv2.copyMakeBorder(t,0,4,(width-t.shape[1])//2,(width-t.shape[1]+1)//2,
       cv2.BORDER_CONSTANT,value=(25,25,25)) for t in thumb]
 cv2.imwrite(str(D/(s+'held.jpg')),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,95])
 Path('heritage/data/'+s+'_held.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 cv2.setNumThreads(2)
 for s in sys.argv[1:]:evaluate(s)
