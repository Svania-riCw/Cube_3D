from cloud import *
import trimesh as tr,manifold3d as md, pymeshfix as mf
def repair(s):
 m=tr.load(D/(s+'small.ply'),process=False)
 v,f=mf.clean_from_arrays(np.asarray(m.vertices,dtype='d'),np.asarray(m.faces,dtype='i'))
 if s=='seli':
  # The sparse Poisson apex may broaden beyond the measured shaft.
  # Constrain only the unsupported tops, using cross-section medians.
  samples=np.load(D/'selicrop.npz')['xyz']
  samples=samples[samples[:,2]>1.40]
  for x in [-.467,.685]:
   for y in [.045,.91]:
    select=(np.linalg.norm(v[:,:2]-[x,y],axis=1)<.22)&(v[:,2]>1.49)
    obs=samples[np.linalg.norm(samples[:,:2]-[x,y],axis=1)<.13]
    ztop=np.percentile(obs[:,2],99.9)
    axes=np.arange(1.48,ztop-.016,.024)
    section=np.array([np.median(obs[abs(obs[:,2]-a)<.018,:2],0) for a in axes])
    zz=v[select,2]
    center=np.stack([np.interp(zz,axes,col) for col in section.T],1)
    radius=np.interp(zz,[1.49,1.535,1.62,ztop],[.045,.025,.015,.002])
    delta=v[select,:2]-center
    v[select,:2]=center+delta*np.minimum(1,radius/np.maximum(np.linalg.norm(delta,axis=1),1e-6))[:,None]
    v[select,2]=np.where(zz>ztop,ztop+(zz-ztop)*.05,zz)
 t=tr.Trimesh(v,f,process=False)
 if t.volume<0:t.invert()
 print('fixed',s,len(f),t.is_watertight,t.is_winding_consistent,t.volume,flush=True)
 mesh=md.Manifold(md.Mesh64(np.asarray(t.vertices,dtype='d'),np.asarray(t.faces,dtype='uint64')))
 print('manifold',mesh.status(),mesh.num_tri(),mesh.volume(),flush=True)
 box=md.Manifold.cube([3.,3.,3.2]).translate([-1.5,-1.5,-.088])
 mesh=(box^mesh)
 raw=mesh.to_mesh64()
 tr.Trimesh(raw.vert_properties[:,:3],raw.tri_verts,process=False).export(D/(s+'fixed.ply'))
 print('clipped',len(raw.tri_verts),mesh.volume(),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:repair(s)
