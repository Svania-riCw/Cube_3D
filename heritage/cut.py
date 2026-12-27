"""Transfer atlas UVs from original triangles onto exactly nine clipped solids."""
from model import *
import trimesh as tr
import manifold3d as md
from scipy.spatial.transform import Rotation
SCENES=['yuh','seli','cend','fulle','det','sri']
TITLES=['Yuhuang','Selimiye','Cendere','Fullerton','Detroit','Mariamman']
FACE='URFDLB'
out=Path('demo/Heritage_3D');out.mkdir(exist_ok=True,parents=True)
def coords(A,B):
 # Barycentric coordinates of the new vertices inside their original face.
 p=A[:,0,None];u=A[:,1,None]-p;v=A[:,2,None]-p;w=B-p
 dot=lambda x,y:(x*y).sum(-1)
 a,b,c,d,e=dot(u,u),dot(u,v),dot(v,v),dot(w,u),dot(w,v)
 det=np.maximum(1e-28,a*c-b*b)
 x=(d*c-e*b)/det;y=(e*a-d*b)/det
 return np.stack([1-x-y,x,y],-1)
def cut(s, output=None):
 a=np.load(D/(s+'uv.npz'))
 m=tr.load(D/(s+'fixed.ply'),process=False)
 assert np.allclose(a['v'][a['f']],m.triangles[a['keep']])
 T=np.full((len(m.faces)+1,3,2),-1.,dtype='d')
 T[1:][a['keep']]=a['uv'][a['f']]
 # A 180 degree turn presents the entrance of the observatory to the viewer.
 if s=='det':m.vertices[:,:2]*=-1
 orig=md.Manifold(md.Mesh64(np.array(m.vertices),np.array(m.faces,'uint64'),face_id=np.arange(1,len(m.faces)+1,dtype='uint64')))
 # Keep a common footing below the irregular perimeter of the fortress.
 if s=='xida':
  pad=md.Manifold.cube([3,3,.051]).translate([-1.5,-1.5,-.088])
  orig=orig+pad
 V=m.vertices; F=m.faces
 cells=[];total=0;counts=[]
 for j in range(9):
  x,y=j%3-1,1-j//3
  cell=orig^md.Manifold.cube([1,1,4]).translate([x-.5,y-.5,-.1])
  raw=cell.to_mesh64()
  total+=cell.volume()
  p=raw.vert_properties[:,:3].copy();f=raw.tri_verts.astype('i')
  assert len(f) and cell.volume()>0
  t=tr.Trimesh(p,f,process=False)
  assert t.is_watertight and t.is_winding_consistent
  ids=np.array(raw.face_id).astype('i')
  if s=="xida":ids[(p[f][:,:,2]<-.06299).all(1)|(ids>=len(T))]=0
  wall=np.any((abs(abs(p[f][:,:,:2]-[x,y])-.5)<.000001).all(1),1)
  tex=(T[ids,0,0]>=0)&~wall
  part=ids[tex];orig_tri=V[F[part-1]]
  bary=coords(orig_tri,p[f[tex]])
  uv=bary@T[part]
  assert np.percentile(np.abs(bary),99.99)<1.001
  # Normalize about each piece center so exploded motion is rigid.
  p-=np.array([x,y,-.088]);p[:,:2]*=.991
  geom=[]
  for use in [True,False]:
   tri=f[tex==use];points=p[tri]
   if use:
    dat=np.concatenate([points,np.clip(uv,0.,1.)],2).astype('f').reshape(-1,5)
   else:dat=points.astype('f').reshape(-1,3)
   dat,ii=np.unique(dat,axis=0,return_inverse=True)
   faces=ii.astype('i').reshape(-1,3)
   sn=tr.Trimesh(dat[:,:3],faces,process=False).vertex_normals.copy()
   bad=~np.isfinite(sn).all(1)|(np.linalg.norm(sn,axis=1)<.9)
   sn[bad]=[0,0,1]
   geom.extend([dat,faces,sn.astype('f')])
  cells.extend(geom)
  counts.append([len(f),cell.volume()])
 print(s,'volume:',orig.volume(),total,'pieces',counts,flush=True)
 assert abs(orig.volume()-total)<1e-5
 np.savez(D/(s+'tiles.npz'),*cells)
 image=cv2.imread(str(D/(s+'top.png')))
 if s=='det':image=cv2.rotate(image,cv2.ROTATE_180)
 assert image.shape==(1152,1152,3)
 folder=Path(output or 'heritage/data')
 cv2.imwrite(str(folder/((s if output else FACE[SCENES.index(s)])+'.png')),image)
 info=json.loads((D/(s+'bake.json')).read_text())
 n=archive(s).stem
 metadata=json.loads((N/n/'meta.json').read_text())
 info.update(name=n,id=s,source='https://huggingface.co/datasets/FUNESWORLD/open-3d-architecture-dataset/resolve/main/pinhole_1600/'+n+'.zip',mvs=metadata,volume=orig.volume(),cells=counts,points=len(PlyData.read(N/n/'fused.ply')['vertex']),triangles=sum(x[0] for x in counts))
 (folder/(s+'.json')).write_text(json.dumps(info,indent=2))
 (folder/(s+'_views.json')).write_bytes((N/n/'selected.json').read_bytes())
if __name__=='__main__':
 for s in sys.argv[1:]:cut(s)
