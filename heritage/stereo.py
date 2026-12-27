"""Compute dense metric geometry from calibrated, undistorted photographs."""
import os, sys, shutil, time, zipfile, argparse, tempfile, json
from pathlib import Path
import numpy as np
import pycolmap as p
P=argparse.ArgumentParser()
P.add_argument('source',type=Path);P.add_argument('dest',type=Path)
P.add_argument('--size',type=int,default=1040);P.add_argument('--views',type=int,default=176)
P.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
P.add_argument('--samples',type=int,default=8)
P.add_argument('--iters',type=int,default=3)
P.add_argument('--neighbors',type=int,default=9)
P.add_argument('--selection',type=Path,help='Replay an exact list of registered training views (JSON)')
P.add_argument('--base',type=Path,default=Path('/tmp'))
a=P.parse_args()
t0=time.time()
dest=a.dest;dest.mkdir(exist_ok=True,parents=True)
def msg(*t): print('MVS',int(time.time()-t0),*t,flush=True)
with tempfile.TemporaryDirectory(dir=a.base,prefix='heritage.') as work:
 w=Path(work)
 if a.source.suffix=='.zip':
  n=a.source.stem
  with zipfile.ZipFile(a.source) as z:
   for name in z.namelist():
    if '/sparse/0/' in name or '/splits/' in name:z.extract(name,w)
   src=w/n;sp=src/'sparse/0';r=p.Reconstruction(sp)
   train=set((src/'splits/train.txt').read_text().splitlines())
   imgs=sorted([im for im in r.images.values() if im.name in train and im.num_points3D>140],key=lambda im:im.name)
   # Select cameras that actually observe the planned crop. Use only the
   # calibrated pose, not any held-out image or a reference surface.
   sites=json.loads(Path(__file__).with_name('sites.json').read_text())
   site=next((v for k,v in sites.items() if n.startswith(k)),None)
   if a.selection:
    chosen=json.loads(a.selection.read_text())
    allowed={im.name:im for im in imgs}
    if not chosen or len(chosen)!=len(set(chosen)) or not set(chosen)<=allowed.keys():
     raise ValueError('Camera list must contain unique, registered training views')
    imgs=[allowed[name] for name in chosen]
   elif site and len(imgs)>2*a.views:
    center=np.array(site['center'])+np.array([0,0,site['width']*.155])
    def useful(im):
     v=center-im.projection_center();d=np.linalg.norm(v)
     return d<site['width']*1.68 and v@im.cam_from_world().rotation.matrix()[2]>max(.32*d,d-site['width']*.36)
    overlap=[im for im in imgs if useful(im)]
    msg('cameras intersecting site',len(overlap))
    if len(overlap)>=a.views:imgs=overlap
   if not a.selection and len(imgs)>a.views:
    # Farthest-point sampling in camera-center and view-direction space.
    c=np.array([im.projection_center() for im in imgs])
    dirs=np.array([im.cam_from_world().rotation.matrix()[2] for im in imgs])
    q=np.concatenate([(c-np.median(c,0))/(np.linalg.norm(np.std(c,axis=0))+1e-8),dirs*.84],axis=1)
    ids=[len(imgs)//2];dist=np.full(len(q),np.inf)
    for _ in range(a.views-1):
     dist=np.minimum(dist,np.sum((q-q[ids[-1]])**2,axis=-1));ids.append(np.argmax(dist))
    imgs=[imgs[i] for i in sorted(ids)]
   keep={im.image_id for im in imgs}
   for k in list(r.images.keys()):
    if k not in keep:r.deregister_frame(r.image(k).frame_id)
   msg(n,'input',len(train),'using',len(keep),r.num_points3D())
   if len(keep)<8:raise ValueError('Not enough registered images')
   for im in imgs:z.extract(n+'/images/'+im.name,w)
   (w/'sparse').mkdir();r.write(w/'sparse');(src/'images').rename(w/'images')
 else:
  for folder in ['images','sparse']:shutil.copytree(a.source/folder,w/folder)
  r=p.Reconstruction(w/'sparse');imgs=list(r.images.values())
 names=[im.name for im in imgs]
 (dest/'selected.json').write_text(json.dumps(names))
 for folder in ['depth_maps','normal_maps','consistency_graphs']:
  (w/'stereo'/folder).mkdir(parents=True,exist_ok=True)
  for name in names:(w/'stereo'/folder/Path(name).parent).mkdir(exist_ok=True,parents=True)
 (w/'stereo/patch-match.cfg').write_text(''.join(f'{name}\n__auto__, {a.neighbors}\n' for name in names))
 (w/'stereo/fusion.cfg').write_text('\n'.join(names)+'\n')
 msg('starting stereo',len(names),a.size)
 opt=p.PatchMatchOptions(max_image_size=a.size,gpu_index=a.gpus,num_threads=12,window_radius=4,window_step=2,num_samples=a.samples,num_iterations=a.iters,geom_consistency=True,filter_min_num_consistent=2,filter_min_triangulation_angle=1.5,cache_size=18)
 p.patch_match_stereo(w,options=opt)
 msg('fusing')
 opts=p.StereoFusionOptions(num_threads=16,max_image_size=a.size,min_num_pixels=3,max_normal_error=19.,max_reproj_error=2.25,max_depth_error=.012,check_num_images=24)
 try:
  p.stereo_fusion(w/'fused.ply',w,options=opts,output_type='ply')
 except Exception:
  shutil.copytree(w,dest/'recovery',dirs_exist_ok=True);raise
 msg('writing', (w/'fused.ply').stat().st_size)
 shutil.copyfile(w/'fused.ply',dest/'fused.ply')
 (dest/'meta.json').write_text(json.dumps(dict(sec=time.time()-t0,cameras=len(names),options=str(opt),fusion=str(opts),version=p.__version__)))
 msg('done')
