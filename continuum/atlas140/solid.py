"""Camera-space depth fusion, silhouette-constrained volumetric completion and nine local rigid tiles."""
import cv2 as cv,sys,os,time,json,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_fill_holes
from skimage.measure import marching_cubes
import fast_simplification as fs,trimesh as tr
sys.path.insert(0,'heritage')
import assets
cv.setNumThreads(1)
src=Path('.cube-local/atlas140')
out=Path('demo/CUBE_3D');here=Path(__file__).parent
records=Path('continuum/atlas/records');assets.out=out
tmp=Path(os.getenv('CACHE140','/tmp/globe/work'));tmp.mkdir(exist_ok=True,parents=True);assets.D=tmp
# Vertical extent of the subject in the reference frame. All measurements are image fractions.
bottom={6:.73,7:.87,8:.97,9:.76,10:.77,11:.9,12:.88,13:.76,14:.74,15:.88,16:.98,17:.69,18:.83,19:.8,20:.95,21:.76,22:.87,23:.81,24:.78,25:.72,26:.86,27:.93,28:.84,29:.84,30:.75,31:.91,32:.93,33:.9,34:.94,35:.79,36:.82,37:.79,38:.94,39:.92,40:.82,41:.96,42:.78,43:.96,44:.94,45:.81,46:.96,47:.62,48:.98,49:.87,50:.62,51:.72,56:.86,57:.89,58:.78,59:.76,60:.94,61:.82,62:.81,63:.91,64:.85,65:.84,66:.61,67:.57,68:.8,70:.77,71:.87,72:.94,74:.66,75:.93,76:.71,78:.86,79:.94,80:.95,81:.88,82:.9,83:.83,84:.95,85:.82,86:.98,87:.93,88:.97,89:.96,90:.91,91:.83,92:.87,93:.8,94:.73,95:.72,96:.83,97:.69,98:.83,99:.62}
skyline={10,11,12,14,18,20,22,23,24,25,28,30,31,34,35,36,37,39,41,42,44,45,49,51,56,57,60,61,71,72,75,78,80,81,82,84,87,90,91,93,95,98,99}
land={8,16,27,33,38,43,46,48,63,64,67,70,79,88,89,97}
rounds={7,26,29,37,45,49,83,85}
terrain={8,16,27,33,38,43,46,48,63,64,67,79,88,89,97}
def blur(a,s):return cv.GaussianBlur(a.astype('f'),(0,0),s)
def project(a):
 d=a['depth'].astype('f');conf=a['depth_conf'];K=a['intrinsics'];P=a['extrinsics']
 H,W=d.shape[1:];y,x=np.mgrid[0:H,0:W].astype('f')
 uv=np.stack([x,y,np.ones_like(x)],-1)
 world=((uv@np.linalg.inv(K[0]).T)*d[0,:,:,None]-P[0,:,3])@P[0,:,:3]
 d0=d[0];acc=d0.copy();weight=np.ones_like(d0);checks=[]
 for j in range(1,len(d)):
  qi=world@P[j,:,:3].T+P[j,:,3]
  uvj=qi@K[j].T;uvj=uvj[:,:,:2]/np.maximum(uvj[:,:,2:],1e-6)
  depth=cv.remap(d[j],uvj,None,cv.INTER_LINEAR)
  confj=cv.remap(conf[j],uvj,None,cv.INTER_LINEAR)
  vis=(depth>0)&(qi[:,:,2]>0)
  delta=np.abs(depth-qi[:,:,2])/np.maximum(depth,.001)
  valid=vis&(delta<.05)&(conf[0]>1.04)&(confj>1.04)
  # Transform agreeing observations back to the reference camera.
  view=qi*(depth/np.maximum(qi[:,:,2],.001))[:,:,None]
  ref=((view-P[j,:,3])@P[j,:,:3])@P[0,2,:3]+P[0,2,3]
  ok=valid&(np.abs(ref-d0)<.06*d0)
  checks.append(int(ok.sum()))
  if ok.sum()<max(400,d0.size*.004):continue
  ww=np.where(ok,np.exp(-delta*24),0)
  acc+=ref*ww;weight+=ww
 return acc/weight,K[0],checks,int((weight>1).sum())
def mask_for(i,s,im):
 h,w=s.shape;y,x=np.mgrid[:h,:w];u=x/w;v=y/h
 building=np.isin(s,[0,1,8,14,25,32,38,40,42,48,51,53,59,61,79,84])
 m=building
 if i in skyline:m=~np.isin(s,[2,4,16,17,21,26,60,68,72])
 if i in [12,36,51,84]:m=np.isin(s,[0,1,34,53,61,42,16,32,25,84])
 if i in [35,37,45,57,81,82,95,17,99]:m=building
 if i in [30,32,79,86]:m=~np.isin(s,[2,21])
 if i in [34,40,41]:m=building|(s==34)
 if i in [49,50,74,76,84]:m=(s==61)|building
 if i in [14,29,44]:m=building
 if i==51:m=(s==34)|building
 if i==13:m&=u<.83
 if i==6:m&=(v<.68)&(abs(u-.355)<.25)
 if i==10:m=building|(s==13)|((v>.42)&(v<.75)&(abs(u-.54)<.24))
 if i==18:m=building|(s==12)
 if i==26:m&=(abs(u-.48)<.23)
 if i==29:m&=(abs(u-.53)<.33)
 if i==59:m&=(u>.24)&(u<.9)
 if i==62:m&=(u>.22)&(u<.91)
 if i==58:
  m&=(u>.089)&(u<.84)
  m|=(v>.55)&(v<.76)&(u>.205)&(u<.72)
 if i==70:m&=(u>.22)&(u<.78)
 if i==85:m&=u>.42
 if i==90:m&=u<.9
 if i==92:m=building|(s==38)
 if i==99:m=(s==34)|building
 if i in land:
  m=(s!=2)&(s!=26)&(s!=60)&(s!=21)
  if i==16:m&=v>.16
  if i==67:m&=v>.32
  if i==88:m&=v>.28
  if i==89:m[:]=True
  if i==70:m=building|(s==6)
 if i==19:m&=v<.78
 if i==76:m&=(v<.71)&(v>.14)
 if i==10:
  m|=((s==16)|(s==4))&(v>.44)&(v<.74)&(abs(u-.52)<.26)
 if i==7:m&=(abs(u-.49)<.235+.06*(v>.70))&(v<.834)
 if i==10:m&=(v<.748)&(u<.84)&(u>.23)
 if i==14:
  b,g,r=cv.split(cv.resize(im,(w,h)).astype(float))
  m=((r>g*1.18)&(r>b*.92)&(r>65)&(v>.28)&(u>.265)&(u<.73))|((s!=2)&(v<.385)&(v>.255)&(u>.26)&(u<.735))
 if i==19:m=building&(s!=12)
 if i==26:m&=(abs(u-.538)<(.036+.071*v))&(v<.806)
 if i==29:m&=v<.83
 if i==45:m=(s==79)|building
 if i==49:
  m=((s!=2)&(v<.42)&(v>.03))|(building&(abs(u-.53)<.156))|((s!=2)&(abs(u-.56)<.065)&(v>.3)&(v<.81))
 if i==50:m&=(u>.255)&(v>.295)
 if i==57:
  # The aerial background is also classified as built area.
  poly=np.float32([[.2,.87],[.23,.7],[.32,.59],[.42,.49],[.46,.34],[.498,.51],[.524,.46],[.592,.008],[.611,.005],[.686,.46],[.722,.4],[.785,.017],[.804,.022],[.878,.48],[.874,.885]])
  mm=np.zeros_like(m,'uint8');cv.fillPoly(mm,[np.int32(poly*[w,h])],1);m=mm>0
 if i==59:
  a=cv.resize(im,(w,h)).astype(float);a0=a.mean(2);m|=(a0<110)&(u>.42)&(u<.86)&(v>.03)&(v<.73)
  m&=(u>.41)&(u<.84)&(v<.75)
  m|=(v>.37)&(abs(u-.666)<(.013+.115*v))&(v<.76)
 if i==66:m|=(s==4)&(v>.51)&(v<.63)
 if i==74:
  gray=cv.resize(im,(w,h)).mean(2);m=((gray<111)&(v<.51)&(u>.17)&(u<.73))|((gray<101)&((abs(u-.195)<.016)|(abs(u-.72)<.016))&(v>.25)&(v<.69))
  m|=(v>.404)&(v<.431)&(u>.19)&(u<.73)
 if i==84:
  color=cv.resize(im,(w,h));b,g,r=cv.split(color.astype(float))
  m=((r>.88*b)&(r>g*1.02)&(v<.82)&(u>.08)&(u<.907)&(v>u*.55-.067))
 if i==58:
  m&=(u>.089)&(u<.84)
  m|=(v>.55)&(v<.76)&(u>.205)&(u<.72)
 if i==70:m&=(u>.22)&(u<.78)
 if i==85:m&=u>.5
 if i==99:m&=(v>.29)&(u>.13)&(u<.88)
 m&=(v<bottom[i]);m=m.astype('uint8')
 m=cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((5,5),'uint8'))
 n,L,stats,_=cv.connectedComponentsWithStats(m)
 m=(stats[:,4][L]>max(50,h*w*.0015))&(L!=0)
 if i not in {14,19,30,32,49,50,51,74,76,84,86,90,99}:m=binary_fill_holes(m)
 if m.mean()<.018:raise ValueError((i,m.mean(),np.unique(s)))
 return m
def landscape(i,d,K):
 # Aerial/terrain views. Remove a fitted ground plane from the perspective point field.
 h,w=d.shape;R=270;step=3/R;B=6
 horizon={8:.07,16:0,27:.11,33:.04,38:0,43:.06,46:.25,48:.03,63:.04,64:.24,67:.23,79:.06,88:.29,89:.06,97:.11}[i]
 y,x=np.mgrid[0:R,0:R].astype('f');u=(x+.5)/R;v=(1-(y+.5)/R)*(1-horizon)+horizon
 uv=np.stack((u,v),-1)
 dep=cv.remap(d,np.stack((u*w,v*h),-1),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
 dep=blur(dep/np.median(dep),.87).clip(.48,1.85)
 # Orthorectify the rays on the observed footprint, retaining only residual height.
 r=(K[1,2]-v*h)/K[1,1];X=(u*w-K[0,2])/K[0,0]*dep;Y=dep;Z=r*dep
 coords=np.stack((X,Y,np.ones_like(Y)),axis=2).reshape(-1,3)
 fit=np.linalg.lstsq(coords,Z.ravel(),rcond=None)[0];delta=Z-(coords@fit).reshape(R,R)
 delta=.6*delta+.4*(delta-blur(delta,28))
 lo,hi=np.percentile(delta,[3,98])
 z=((delta-lo)/max(hi-lo,.001)).clip(0,1.16)
 strength={8:.76,88:.94,79:.86,89:.36,46:.54,97:.52}.get(i,.65)
 rim=np.minimum(np.minimum(x,y),np.minimum(R-1-x,R-1-y))
 heights=4+((.08+strength*z)*(.56+.44*np.minimum(1,rim/34)))/step
 field=np.clip(heights[None,...]-np.arange(int(heights.max()+4))[:,None,None],0,1).astype('f')
 return gaussian_filter(field,.59),uv,step,B

def geometry(i,im,d,K,m):
 if i in terrain:return landscape(i,d,K)
 H,W=d.shape
 y,x=np.where(m);l,r=x.min(),x.max()+1;t,b=y.min(),y.max()+1
 # Clip unattached skyline fragments. Keep a common metric scale in each view.
 hh=b-t;ww=r-l;u0=(l+r)/2
 width=min(2.75,1.78*ww/hh);height=width*hh/ww
 if i in land:width=2.75;height=min(1.14,height*.62)
 if i in [26,29,57,59,62,75,83,85]:height=min(1.96,height*1.1)
 if i in [17,50,66,74,99]:height=min(.96,height*1.15)
 if i in [13,20,31,37,56,58,81,82,95]:width=min(width,2.46);height=min(1.64,height)
 if i in [14,19,50,51,66,74,76,84,99]:height=min(1.43,max(.85,height*1.18))
 if i in [7,26,29,49,59]:width=min(1.98,width);height=1.8
 if i==35:height=1.11
 if i==57:height=1.94;width=1.38
 if i in [32,86]:width=1.53;height=1.67
 # Estimate front coordinates from the camera rays, suppressing distant outliers.
 z=cv.medianBlur(np.ascontiguousarray(d),5)
 med=np.median(z[m]);f=max(.35*W,float(K[0,0]))
 ratio=(z/med).clip(.53,1.67)
 norm=blur(m,2.15);z=blur((ratio-1)*m,2.15)/np.maximum(norm,.001)
 front=z*(f*width/ww);lo,hi=np.percentile(front[m],[4,96]);mid=(lo+hi)/2
 span=1.44 if i in land else .76 if i in [10,12,13,28,33,39,40,58,68,72,75,87,95] else .46
 front=np.clip((front-mid)*min(span/max(hi-lo,.0001),1.25),-span*.64,span*.64)
 # A narrow field of view approximates a scaled architectural elevation.
 R=270;step=3/R;nx=R
 nz=int(np.ceil(height/step))+6
 xv=(np.arange(nx,dtype='f')+.5)*step-1.5;zv=(np.arange(nz,dtype='f')+.5)*step
 X,Z=np.meshgrid(xv,zv)
 U=u0+X*ww/width;V=b-Z*hh/height
 def sample(a,interp=cv.INTER_LINEAR):return cv.remap(a,U,V,interp,borderMode=cv.BORDER_CONSTANT)
 for _ in range(2):
  corr=1+(sample(z).clip(-.36,.36))*(.08 if i in land else .14)
  U=(u0+X*ww/width/corr).astype('f');V=(b-Z*hh/height/corr).astype('f')
 field=sample(m.astype('f'))>.45
 if i in land:field=cv.morphologyEx(field.astype('uint8'),cv.MORPH_CLOSE,np.ones((7,5),'uint8'))>0
 delta=sample(front.astype('f'))
 if i in land:delta=delta*.68+(Z/height-.5)*.85
 # Complete hidden cross-sections in volume, not by lifting the image off a plane.
 dist=cv.distanceTransform(field.astype('uint8'),cv.DIST_L2,5)*step
 row=np.arange(nx)[None,:];left=np.maximum.accumulate(np.where(~field,row,-1),axis=1)
 right=np.minimum.accumulate(np.where(~field,row,nx)[:,::-1],axis=1)[:,::-1]
 rad=(right-left-1)*step/2;off=(row-(right+left)/2)*step
 circle=np.sqrt(np.maximum(0,rad**2-off**2))
 if i in land:
  # Foreshortening of downward views and a curved grounding plane.
  delta=np.clip((Z/height-.50)*1.52 + delta*.58,-1.18,1.12)
 if i in rounds:
  radius=np.minimum(circle*(.67 if i==7 else .81),.80)
  center=delta*(.09 if i in [7,26,29,59] else .4)
  y0=center-radius;y1=center+radius
 elif i in (35,81,82):
  radius=np.minimum(rad*.68,.92)
  if i in (81,82):
   ramp=np.clip(1-Z/height,0,1);radius=.25+.77*np.round(ramp*10)/10
  else:radius=np.minimum(.96,(1-Z/height)*1.15+.01)
  y0=delta*.16-radius*(1-.21*np.minimum(1,abs(off)/np.maximum(.05,rad)));y1=delta*.1+radius
 else:
  thick=np.clip(.12+dist*1.6+np.minimum(.6,rad*.45),.13,1.28)
  if i in (14,50,74,76,84,90,99):thick=np.minimum(.32,.065+dist*1.65+rad*.22)
  if i in land:thick=np.clip(.26+dist*2.7,.19,.66)
  if i in (7,11,13,19,21,24,56,58,65,75,95):thick=np.minimum(thick,1.10)
  y0=delta-.46*thick;y1=np.maximum(y0+.068,delta*.38+thick*.54)
  if i in land:y0=delta-thick*.44;y1=delta+thick*.56
  if i in [14,50,74,84,59]:y0=y0*.42-.025;y1=y1*.42+.045
 y0=np.where(field,y0,0);y1=np.where(field,y1,0)
 for a in [y0,y1]:a[:]=blur(a,1.05)/np.maximum(.05,blur(field,1.05))
 yy=xv[None,:,None]
 occ=(yy>=y0[:,None,:])&(yy<=y1[:,None,:])&field[:,None,:]
 # Connect foundations to cut blocks, preserving open spans above ground.
 if i in land:
  occ=np.maximum.accumulate(occ[::-1],axis=0)[::-1].copy()
 if i not in [14,19,26,29,49,50,51,59,74,76,84,90,99]:
  support=occ[:max(1,int(nz*.24))].copy()
  occ[:len(support)]|=np.maximum.accumulate(support[::-1],0)[::-1]
 if i in (50,74):
  for frac in {50:[.055,.21,.52,.81,.96],74:[.16,.80],76:[.12,.88],84:[.06,.28,.49,.65,.79,.91]}[i]:
   x0=round((frac-.5)*width/step+nx/2)
   s=occ[:,:,x0-2:x0+2];valid=np.where(s)
   if len(valid[0]):
    y0i=int(np.median(valid[1]));occ[:int(np.median(valid[0]))+1,y0i-4:y0i+4,x0-2:x0+2]=1
 # Keep anchored shapes. Large detached parts are seated on the backing.
 from scipy.ndimage import label,find_objects
 lab,N=label(occ);count=np.bincount(lab.ravel())
 threshold=max(65,occ.sum()*.00045)
 for j,box in enumerate(find_objects(lab),1):
  if count[j]<threshold:occ[box][lab[box]==j]=False;continue
  if box[0].start>0 and count[j]<threshold*4:occ[box][lab[box]==j]=False;continue
  if box[0].start>0:
   p=lab[box]==j;occ[box][p]=0
   occ[:p.shape[0],box[1],box[2]]|=p
 if not occ.any():raise ValueError('empty mesh')
 # Place a shallow common backing under the scene before nine-way clipping.
 base=6
 vol=gaussian_filter(np.concatenate([np.ones((base,R,R),'f'),occ.astype('f')]),(.66,.65,.66),mode='nearest')
 uv=np.stack([np.clip(U/W,0,1),np.clip(V/H,0,1)],-1)
 return vol,uv,step,base
def mesh(i):
 begin=time.time();k='view%03d'%i;folder=src/'input'/str(i)
 info=json.loads((folder/'index.json').read_text())
 a=np.load(src/'fused'/f'{i}.npz');d,K,checks,total=project(a);H,W=d.shape
 assert len(a['depth'])==len(info['files'])
 im=cv.imread(str(folder/(info['files'][0]+'.jpg')))
 sem=cv.resize(cv.imread(str(src/'seg'/f'{i}.png'),0),(W,H),interpolation=cv.INTER_NEAREST)
 m=mask_for(i,sem,im);vol,uv,step,base=geometry(i,im,d,K,m)
 # Extrapolate a small texture gutter around the silhouette to prevent sky fringes.
 srcmask=cv.resize(m.astype('uint8'),(im.shape[1],im.shape[0]),interpolation=cv.INTER_NEAREST)
 iy,ix=distance_transform_edt(1-srcmask,return_distances=False,return_indices=True)
 tex=im if i in terrain else im[iy,ix]
 # The lower swatches distinguish unobserved material and the miniature base.
 rng=np.random.default_rng(i);sz=448
 def grain(color,grain):
  z=sum(cv.resize(rng.standard_normal((n,n)).astype('f'),(sz,sz),interpolation=cv.INTER_CUBIC)*a for n,a in ((7,3),(24,2.9),(100,2.9),(448,4)))
  return np.clip(color+z[:,:,None]*grain,0,255).astype('uint8')
 material=np.median(im[srcmask>0],axis=0)*.83+[25,25,25]
 stone=grain(material,1.55)
 lawn=i in [7,9,13,16,17,18,19,20,21,23,24,26,28,33,37,39,42,45,47,51,56,58,61,62,65,67,68,70,75,78,81,82,83,85,88,91,92,94,96]
 water=i in [6,14,50,59,64,66,74,76,95,97]
 floor=grain(np.array([95,133,146] if lawn else [153,134,72] if water else [143,173,199]),1.5 if lawn else 1)
 if water:floor=cv.GaussianBlur(floor,(13,1),3)
 for e,col in [(2,(60,75,92)),(5,(100,180,212)),(8,(45,83,95))]:
  cv.rectangle(floor,(e,e),(sz-1-e,sz-1-e),col,2)
 tile=np.vstack([cv.resize(tex,(sz*2,sz*2)),np.hstack([stone,floor])])
 cv.imwrite(str(tmp/(k+'atlas.jpg')),tile,[cv.IMWRITE_JPEG_QUALITY,92])
 result=[];counts=[];n=vol.shape[2]//3
 for j in range(9):
  x,y=j%3,2-j//3
  block=vol[:,y*n:y*n+n,x*n:x*n+n]
  v,f,_,_=marching_cubes(np.pad(block,1),level=.484,allow_degenerate=False)
  v=(v[:,::-1].copy()-.5)*step
  f=f[:,::-1].copy()
  target=max(450,min(7600,int(185+len(f)*.082)))
  v,f=fs.simplify(v.astype('d'),f.astype('i'),target_count=target,agg=5)
  v[:,:2]=v[:,:2].clip(0,1);v[:,2]=v[:,2].clip(min=0)
  model=tr.Trimesh(v,f,process=True,validate=True)
  if model.volume<0:model.invert()
  v=np.array(model.vertices);f=np.array(model.faces)
  assert min(model.extents[:2])>.965 and np.min(v[:,2])<.02
  nv=np.array(model.vertex_normals);nv[np.linalg.norm(nv,axis=1)<.8]=[0,0,1]
  t=v[f];wall=np.any(((t[:,:,:2]<.004).all(1)|(t[:,:,:2]>.996).all(1)),axis=1)
  normal=np.array(model.face_normals)
  photo=(t[:,:,2].mean(1)>(base+.05)*step)&~wall
  oblique=(abs(normal[:,1])<.33)&photo
  if i in land:oblique&=normal[:,2]<.25
  if i in terrain:oblique[:]=False
  floor=(~photo)&(~wall)&(normal[:,2]>.57)
  photo&=~oblique
  coords=np.c_[(v[:,0]+x)/step-.5,v[:,2]/step-.5-base].astype('f')
  texuv=cv.remap(uv,coords.reshape(-1,1,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).reshape(-1,2)
  if i in terrain:texuv=cv.remap(uv,np.c_[(v[:,0]+x)/step-.5,(v[:,1]+y)/step-.5].astype('f').reshape(-1,1,2),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).reshape(-1,2)
  texuv[:,1]*=.665
  stoneuv=np.c_[.02+.455*(v[:,1]+y)/3,.68+.30*np.minimum(1,v[:,2]/2.)]
  topuv=np.c_[.502+.496*(v[:,0]+x)/3,.668+.33*(1-(v[:,1]+y)/3)]
  v[:,:2]=(v[:,:2]-.5)*.991;v[:,2]+=.003
  chunks=[];faces=[];normals=[];offset=0
  for use,uvsrc in ((photo,texuv),(oblique,stoneuv),(floor,topuv)):
   ids,idx=np.unique(f[use],return_inverse=True)
   chunks.append(np.c_[v[ids],uvsrc[ids]]);faces.append(idx.reshape(-1,3)+offset)
   normals.append(nv[ids]);offset+=len(ids)
  result.extend((np.vstack(chunks).astype('f'),np.vstack(faces).astype('i'),np.vstack(normals).astype('f')))
  ids,idx=np.unique(f[~(photo|oblique|floor)],return_inverse=True)
  result.extend((v[ids].astype('f'),idx.reshape(-1,3).astype('i'),nv[ids].astype('f')))
  counts.append(len(f))
 np.savez(tmp/(k+'tiles.npz'),*result)
 assets.SCENES=[k];assets.build([k],k,False,'Wikimedia Commons photos, see accompanying Evidence/photo-credits.json. DA3-LARGE inferred geometry. Unobserved surfaces completed.')
 info.update(method='DA3-LARGE camera and depth prediction, cross-view depth agreement, silhouette-constrained solid completion',device='NVIDIA A100',resolution=[W,H],points=int(m.sum()),consistent=checks,fused=total,cells=counts,triangles=sum(counts),camera=K.tolist(),poses=a['extrinsics'].tolist())
 (records/(k+'.json')).write_text(json.dumps(info,indent=1))
 print('done',i,sum(counts),total,round(time.time()-begin,2),flush=True)
if __name__=='__main__':
 import traceback
 for i in list(map(int,sys.argv[1:])) or sorted(bottom):
  try:mesh(i)
  except Exception as e:print('FAILED',i,e,flush=True);traceback.print_exc()
