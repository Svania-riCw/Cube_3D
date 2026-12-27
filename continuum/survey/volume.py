"""Multi-return airborne laser scans to occupied voxels. GPU worker."""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, json,sys,os,time
torch.set_num_threads(2)
assert torch.cuda.is_available()
gpu='cuda'
dst=Path(os.getenv('VOLUMES',str(Path.home()/'cube_relief_runs/survey')));dst.mkdir(exist_ok=True,parents=True)
raw=Path('.cube-local/survey/raw')
def build(k):
 a=np.load(raw/(k+'.npz'));p=a['p'];cl=a['cl'];w=float(a['w'])
 # resolution near local return spacing, up to 420 horizontal samples
 R=max(168,min(420,round(len(p)**.5*.79)));step=w*2/R
 ground=p[cl==2,2];base=np.percentile(ground if len(ground)>80 else p[:,2],2)-.55
 if k=='liberty':base=-.65
 if k=='surveymont':roof_height=153.0
 roof=max(np.percentile(p[:,2],99.975)-base,5)
 if k=='surveymont':roof=roof_height
 if k=='stpatrick':roof=115
 if k=='grandcentral':roof=90
 print('scan',k,len(p),'base/roof',round(base,2),round(roof,2),flush=True)
 valid=(p[:,2]-base<roof+2.2)
 # Suppress diffuse canopy returns when the source has classified buildings.
 if np.sum(cl==6)>len(cl)*.015:valid &= ~np.isin(cl,[3,4,5])
 q=torch.as_tensor(p[valid],device=gpu)
 cells=((q[:,:2]+w)/step).long().clamp_(0,R-1)
 ind=cells[:,1]*R+cells[:,0]
 z=(q[:,2]-base).clamp_min(0)
 peak=torch.full((R*R,),-1.,device=gpu);peak.scatter_reduce_(0,ind,z,'amax');peak=peak.view(1,1,R,R)
 def smooth(x,n=3):return F.avg_pool2d(x,n,1,n//2,count_include_pad=False)
 def grow(x,n=3):return F.max_pool2d(x,n,1,n//2)
 # Expand only into unsampled cells, then remove isolated returns.
 for _ in range(6):
  ok=(peak>=0).float();cnt=smooth(ok)
  peak=torch.where((peak<0)&(cnt>0),smooth(peak.clamp_min(0))/cnt.clamp_min(1e-6),peak)
 peak=peak.clamp_min(0)
 def median(x,n):return F.pad(x,(n//2,)*4,mode='replicate').unfold(2,n,1).unfold(3,n,1).flatten(-2).median(-1).values
 peak=median(peak,3)
 peak=torch.maximum(peak,-grow(-grow(peak,3),3)*.995)
 # Surface-supported solids retain gaps when separate returns and open
 # sightlines support them. Ground returns near a span are not filled up to its deck.
 H=max(40,min(440,int(roof/step*1.46)+5));dz=(roof+2.4)/H
 zz=(torch.arange(H,device=gpu)+.5)*dz
 occ=zz[:,None,None]<peak[0]+step*.4
 if k in ['gard','chenonceau','washington','triomphe','unisphere','liberty','pompidou','grand','yankee']:
  hits=torch.zeros(H*R*R,device=gpu,dtype=torch.float16)
  hits[(z/dz).long().clamp_(0,H-1)*R*R+ind]=1
  hits=hits.view(1,1,H,R,R)
  v=F.max_pool3d(hits,(3,3,3),1,1)>0
  observed=v[0,0];above=observed.flip(0).byte().cummax(0).values.flip(0).bool()
  below=observed.byte().cummax(0).values.bool()
  void=(~observed)&above&below
  rad=max(2,round(1.35/dz))
  gap=-F.max_pool3d(-void[None,None].half(),(rad*2+1,3,3),1,(rad,1,1))[0,0]>.5
  if k in ['unisphere','liberty','gard','chenonceau','washington','triomphe']:occ&=~gap
 if k=='surveygard':
  # Use the measured side elevation of the aqueduct, retaining voids below the arches.
  along=q[:,0];cross=q[:,1];height=q[:,2]
  band=torch.where(height>41,(cross>=-6.2)&(cross<=1.1),(cross>=-6.5)&(cross<=8.2))
  profile=torch.zeros(H*R,device=gpu)
  profile[((z[band]/dz).long().clamp(0,H-1)*R+cells[band,0])]=1
  profile=profile.view(1,1,H,R)
  def close(a,n):return -grow(-grow(a,n),n)
  contour=torch.where(zz[:,None]+base<60,close(profile,7)[0,0],close(profile,3)[0,0])>.1
  y=((torch.arange(R,device=gpu)+.5)*step-w)[None,:,None];h=(zz+base)[:,None,None]
  thickness=torch.where(h>60,(y+2.9).abs()<1.85,torch.where(h>41,(y+2.8).abs()<2.8,(y-.85).abs()<6.8))
  occ=torch.where((y-.7).abs()<=7.8,contour[:,None,:]&thickness,occ)
  occ|=h<22.1
 occ[0]=True
 # Smooth the surface normals without losing the connected backing.
 field=F.avg_pool3d(occ.float()[None,None],3,1,1,count_include_pad=False)[0,0]
 field[0]=1
 vol=np.packbits((field>=.49).cpu().numpy(),axis=2)
 tmp=dst/(k+'.next.npz')
 np.savez_compressed(tmp,vol=vol,r=R,w=w,dz=dz,base=base,device=torch.cuda.get_device_name(),points=len(p))
 tmp.replace(dst/(k+'.npz'));print('done',k,R,H,flush=True)
if __name__=='__main__':
 for k in sys.argv[1:] or [p.stem for p in raw.glob('*.npz') if not (dst/p.name).exists()]:
  try:build(k)
  except Exception as exc:print('error',k,exc,flush=True)
