import os,sys,types
from cloud import *
from scipy.spatial import cKDTree
import time
cfg=json.loads(Path(__file__).with_name('sites.json').read_text())
def basis(s):
 t=cfg[s];a=np.deg2rad(t['angle']);R=np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1]])
 return np.array(t['center']),t['width']/3,R
def surface(s):
 from scipy.ndimage import gaussian_filter,median_filter
 t=cfg[s];cen,scale,R=basis(s)
 p,c,n=data(s);print(s,len(p),'points',flush=True)
 p=(p-cen)@R.T/scale
 mask=(np.abs(p[:,:2]).max(1)<1.67)&(p[:,2]>t['floor']/scale)&(p[:,2]<t['ceiling']/scale)
 if s=='fulle':
  # Exclude the detached skyline outside the riverfront hotel footprint.
  mask &= ~((p[:,2]>.34)&((p[:,0]<-1.03)|((p[:,0]<-.655)&(p[:,1]<-.52))|((p[:,0]<-.40)&(p[:,1]<-1.19))))
 p,c,n=p[mask],c[mask],n[mask]@R.T
 sel=np.linalg.norm(n,axis=1)>.5;p,c,n=p[sel],c[sel],n[sel]
 print('crop',len(p),np.percentile(p[:,2],[.1,1,5,50,95,99,99.9]),flush=True)
 # Reject isolated matches in normalized tile coordinates.
 d,_=cKDTree(p).query(p,k=[8],workers=5)
 ok=d[:,0]<.033
 x=p[ok];colors=c[ok];norm=n[ok]
 look(x,colors,D/(s+'crop.jpg'),[0,0,.43,3.32],600)
 np.savez(D/(s+'crop.npz'),xyz=x.astype('f'),colors=colors,n=norm.astype('f'))
 print('supported',len(x),'median normal',np.median(norm,0),flush=True)
 return x,colors,norm
def openmesh():
 # Headless geometry installation without optional viewer and learning modules.
 for k in ['ml','visualization']:
  sys.modules.setdefault('open3d.'+k,types.ModuleType('open3d.'+k))
 import open3d as o
 return o
def compute(s,p,c,n,depth):
 o=openmesh();V=o.utility.Vector3dVector
 # Bottom backing extends past all crop planes. The underside is removed by clipping.
 x=np.linspace(-1.665,1.665,179)
 xy=np.array(np.meshgrid(x,x)).reshape(2,-1).T
 z=-.18
 block=np.c_[xy,np.full(len(xy),z)]
 pn=np.tile([0,0,-1],(len(xy),1))
 if s=='fulle':
  # A low plinth closes the margins beyond the photographed shoreline.
  edge=xy[np.abs(xy).max(1)>1.31]
  block=np.vstack([block,np.c_[edge,np.full(len(edge),.009)]])
  pn=np.vstack([pn,np.tile([0,0,1],(len(edge),1))])
 pc=o.geometry.PointCloud()
 pc.points=V(np.vstack([p,block]));pc.normals=V(np.vstack([n,pn]))
 pc=pc.voxel_down_sample(.0048)
 pc.normalize_normals()
 print('Poisson',len(pc.points),depth,flush=True)
 m,d=o.geometry.TriangleMesh.create_from_point_cloud_poisson(pc,depth=depth,scale=1.19,n_threads=6,linear_fit=True)
 ids,sizes,areas=m.cluster_connected_triangles()
 print('components',len(sizes),'largest',sorted(sizes)[-5:],flush=True)
 m.remove_triangles_by_mask(np.asarray(ids)!=np.argmax(sizes));m.remove_unreferenced_vertices()
 print('closed',m.is_edge_manifold(False),'orientable',m.is_orientable(),flush=True)
 f=D/(s+'raw.ply');o.io.write_triangle_mesh(str(f),m)
def reduce(s,target):
 import trimesh as tr,manifold3d as md
 import fast_simplification as fs
 m=tr.load(D/(s+'raw.ply'),process=False)
 v,f=fs.simplify(np.asarray(m.vertices),np.asarray(m.faces,dtype=np.int32),target_count=target,agg=5)
 sm=tr.Trimesh(v,f,process=True,validate=True)
 sm.fill_holes()
 print('decimated',len(sm.faces),'watertight',sm.is_watertight,'oriented',sm.is_winding_consistent,'bounds',sm.bounds,flush=True)
 sm.export(D/(s+'small.ply'))
 from repair import repair
 repair(s)
if __name__=='__main__':
 s=sys.argv[1]
 if 'reduce' not in sys.argv:
  if 'cache' in sys.argv:
   v=np.load(D/(s+'crop.npz'));p,c,n=v['xyz'],v['colors'],v['n']
  else:p,c,n=surface(s)
  compute(s,p,c,n,int(os.getenv('DEPTH',9)))
 reduce(s,int(os.getenv('TARGET',55000)))
