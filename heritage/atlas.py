from model import *
import trimesh as tr,xatlas as xa,ctypes as ct,subprocess
def parametrize(s,W):
 m=tr.load(D/(s+'fixed.ply'),process=False)
 a=xa.Atlas()
 v=np.asarray(m.vertices,dtype='f')
 f=np.asarray(m.faces,dtype='i')
 corner=v[f]
 # Omit the introduced section walls and the flat backing from the photo atlas.
 outside=np.any((abs(abs(corner[:,:,:2])-1.5)<1e-5).all(1),1)|(corner[:,:,2]<-.0879).all(1)
 if s in ('poli','bulg'):
  outside|=(corner[:,:,2]>(1.093 if s=='poli' else .916)).all(1)
 f=f[~outside]
 a.add_mesh(v,f)
 pack=xa.PackOptions();pack.padding=4;pack.resolution=W;pack.bilinear=True
 co=xa.ChartOptions();co.max_iterations=1
 a.generate(co,pack)
 ids,faces,uv=a[0]
 print('charts',a.chart_count,'packed',a.width,a.height,'mesh',v.shape,faces.shape,flush=True)
 pos=v[ids]
 np.savez(D/(s+'uv.npz'),v=pos,f=faces,uv=uv,ids=ids,keep=~outside)
def bake(s,W):
 A=np.load(D/(s+'uv.npz'));v=A['v'].copy();f=A['f'].astype('i');uv=A['uv']
 src=archive(s);z=zipfile.ZipFile(src)
 selected=set(json.loads((N/src.stem/'selected.json').read_text()))
 frames=json.loads(z.read(src.stem+'/transforms.json'))['frames']
 cen,scale,R=basis(s)
 lib=ct.CDLL(str(D/'bake.so'))
 def ptr(x):
  assert x.flags.c_contiguous
  return ct.c_void_p(x.ctypes.data)
 screen=np.c_[uv*W-.5,np.zeros(len(uv))].astype('f')
 sm=np.zeros((W,W,10),'f');lib.init(W,len(f),ptr(v),ptr(screen),ptr(f),ptr(sm))
 count=0;begin=time.time()
 for item in frames:
  name=Path(item['file_path']).name
  if name not in selected:continue
  M=np.array(item['transform_matrix'])
  cam=np.ascontiguousarray(R@(M[:3,3]-cen)/scale,dtype='f')
  T=(M[:3,:3]@np.diag([1,-1,-1])).T@R.T
  K=np.array([[item['fl_x'],0,item['cx']],[0,item['fl_y'],item['cy']],[0,0,1]])
  P=np.ascontiguousarray(K@np.c_[T,-T@cam],dtype='f')
  img=cv2.imdecode(np.frombuffer(z.read(src.stem+'/images/'+name),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
  h,w=img.shape[:2];assert (w,h)==(item['w'],item['h'])
  lib.blend(W,len(v),len(f),ptr(v),ptr(f),ptr(sm),ptr(P),ptr(cam),w,h,ptr(img))
  count+=1
  if count%40==0:print(s,'projected',count,round(time.time()-begin,1),flush=True)
 print(s,'cameras',count,len(selected))
 assert count==len(selected)
 valid=(sm[:,:,3:6]**2).sum(-1)>.1;ok=sm[:,:,9]>0
 rgb=sm[:,:,6:9]/np.maximum(sm[:,:,9:],1e-10)
 coverage=ok.sum()/valid.sum()
 missing=valid&~ok
 print('camera coverage',coverage,'fallback',missing.sum(),flush=True)
 if missing.any():
  obs=np.load(D/(s+'crop.npz'));tree=cKDTree(obs['xyz']);dd,idx=tree.query(sm[:,:,:3][missing],k=4,workers=5)
  rgb[missing]=obs['colors'][idx].mean(1)
 # Dilation avoids atlas boundary bleed in GPU mipmaps.
 from scipy.ndimage import distance_transform_edt
 iy,ix=distance_transform_edt(~valid,return_distances=False,return_indices=True)
 out=np.clip(rgb[iy,ix],0,255).astype('uint8')[:,:,::-1].copy()
 out=cv2.addWeighted(out,1.36,cv2.GaussianBlur(out,(0,0),1.0),-.36,0)
 cv2.imwrite(str(D/(s+'atlas.jpg')),out,[cv2.IMWRITE_JPEG_QUALITY,96])
 (D/(s+'bake.json')).write_text(json.dumps(dict(cameras=count,coverage=coverage,resolution=W)))
if __name__=='__main__':
 cv2.setNumThreads(2)
 W=int(os.getenv('RES',2048))
 for s in sys.argv[1:]:
  if not os.environ.get('SKIP_UV'):parametrize(s,W)
  bake(s,W)
