"""Contour the GPU occupancy field on a common grid, close and texture the nine pieces."""
import numpy as np,trimesh as tr,fast_simplification as fs,sys,os,json,cv2,time
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from pathlib import Path
sys.path.insert(0,'heritage')
import assets
from cloud import D
V=Path(os.environ['VOLUMES'])
S=Path(os.getenv('SURVEY_DIR','/tmp/pixel/laz/sets'))
O=Path('demo/CUBE_3D')
records=Path('continuum/atlas/records')
cv2.setNumThreads(1)
def extract(k):
 start=time.time();a=np.load(V/(k+'.npz'));R=int(a['r']);w=float(a['w']);dz=float(a['dz'])
 occ=np.unpackbits(a['vol'],axis=2)[:,:,:R]
 n=R//3;h=occ.shape[0];p=(R-3*n)//2
 occ=occ[:,p:p+3*n,p:p+3*n]
 # Physical backing below the first sampled return and isotropic smoothing.
 B=max(3,int(.024*w/dz))
 field=gaussian_filter(np.concatenate([np.ones((B,n*3,n*3),'f'),occ.astype('f')]),(1.2,1.45,1.45) if k=="liberty" else (.69,.83,.83),mode='nearest')
 img=cv2.imread(str(S/(k+'.jpg')))
 # Two UV regions: original ortho for roofs, a diffuse approximation on unobserved walls.
 m=1024
 img=cv2.resize(img,(m,m),interpolation=cv2.INTER_AREA)
 wall=cv2.resize(cv2.GaussianBlur(img,(0,0),6),(m,192))
 wall=np.clip(0.39*wall+[94,105,111],0,255).astype('uint8')
 atlas=np.concatenate([img,wall],axis=0)
 cv2.imwrite(str(D/(k+'atlas.jpg')),atlas,[cv2.IMWRITE_JPEG_QUALITY,92])
 result=[];counts=[]
 for j in range(9):
  x,y=j%3,2-j//3
  region=field[:,y*n:y*n+n,x*n:x*n+n].copy()
  region[:max(2,B-1)]=1
  v,f,_,_=marching_cubes(np.pad(region,1),level=.471,allow_degenerate=False,gradient_direction='descent')
  v=(v[:,::-1].copy()-.5);v[:,:2]/=n;v[:,2]*=(dz*1.5/w)
  mesh=tr.Trimesh(v,f,process=False)
  if mesh.volume<0:mesh.invert()
  chunks=mesh.split(only_watertight=False)
  mesh=max(chunks,key=lambda t:abs(t.volume))
  target=min(4800,max(1000,int(len(mesh.faces)*.123)))
  for frac in [1.,1.6,2.1,2.9,3.8,4.5,6.0,100]:
   nv,nf=fs.simplify(np.array(mesh.vertices),np.array(mesh.faces,dtype='i'),target_count=min(len(mesh.faces),int(target*frac)),agg=5)
   m0=tr.Trimesh(nv,nf,process=True,validate=True)
   if not m0.is_watertight:m0.fill_holes()
   if not m0.is_volume and frac<=3.:
    import pymeshfix
    nv,nf=pymeshfix.clean_from_arrays(np.array(m0.vertices,dtype='d'),np.array(m0.faces,dtype='i'))
    m0=tr.Trimesh(nv,nf,process=False)
   if m0.is_volume and m0.volume>mesh.volume*.92 and min(m0.extents[:2])>.95:break
  if not m0.is_volume or min(m0.extents[:2])<.95 or m0.volume<mesh.volume*.92:raise ValueError((k,j,'open cell',len(mesh.faces)))
  v=np.array(m0.vertices);f=np.array(m0.faces)
  v[:,:2]=np.clip(v[:,:2],0,1);v[:,2]=v[:,2].clip(min=0)
  tri=v[f];side=np.any(((tri[:,:,:2]<.004).all(1)|(tri[:,:,:2]>.996).all(1)),1)|(tri[:,:,2]<.003).all(1)
  normal=m0.face_normals
  vertn=np.array(m0.vertex_normals)
  v[:,:2]=(v[:,:2]-.5)*.991
  v[:,2]+=.003
  for mask in [~side,side]:
   faces=f[mask];walls=normal[mask,2]<.435
   flat=faces.reshape(-1)
   if side is mask:walls[:]=False
   keys=flat+np.repeat(walls,3)*len(v)
   ids,idx=np.unique(keys,return_inverse=True)
   vert=ids%len(v);vv=v[vert]
   if mask is not side:
    uv=(vv[:,:2]/.991+[x+.5,y+.5])/3
    uv[:,1]=1-uv[:,1];uv[:,1]=np.where(ids>=len(v),1025+uv[:,1]*190,uv[:,1]*1022+1)/1216
    vv=np.column_stack([vv,uv])
   nn=vertn[vert].copy()
   nn[np.linalg.norm(nn,axis=1)<.5]=[0,0,1]
   result.extend([vv.astype('f'),idx.reshape(-1,3).astype('i'),nn.astype('f')])
  counts.append([len(f),float(m0.volume)])
 np.savez(D/(k+'tiles.npz'),*result)
 info=json.loads((S/(k+'.json')).read_text())
 credit='USGS 3DEP / NYS Orthoimagery' if 'usgs' in info['sources'][0] else 'IGN LiDAR HD / BD ORTHO - Licence Ouverte 2.0'
 assets.SCENES=[k];assets.out=O;assets.build([k],k,False,credit)
 info.update(cells=counts,triangles=sum(t[0] for t in counts),device=str(a['device']),points=int(a['points']),width=w*2,resolution=[R,R,h],method='Airborne LiDAR occupancy reconstruction + orthophoto projection')
 (records/(k+'.json')).write_text(json.dumps(info,indent=2))
 print('done',k,info['triangles'],round(time.time()-start,2),flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:
  try:extract(k)
  except Exception:
   import traceback;traceback.print_exc()
