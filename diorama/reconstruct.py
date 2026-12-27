"""Orthographic silhouette drawings -> visual hulls. Units are tile widths."""
import json, argparse, math
from pathlib import Path
import numpy as np
import cv2
import torch

# front elevations as (height, half width). Each band has an independent material.
designs = {
 'eave': (4, .91, [(0,.48),(.023,.49),(.047,.362),(.085,.266),(.14,.18)]),
 'spire': (8,1, [(0,.239),(.033,.244),(.061,.206),(.27,.098),(.442,.043),(.519,.012)]),
 'beacon': (16,1,[(0,.244),(.042,.245),(.07,.217),(.80,.148),(.86,.151)]),
 'dune': (4,1,[(0,.626),(.812,.008)]),
 'crown': (8,.82,[(0,.302),(.065,.304),(.112,.269),(.625,.245),(.725,.217),(.768,.211),(.96,.126),(1.087,.108),(1.253,.014)]),
 'mill': (12,1,[(0,.286),(.06,.291),(.115,.251),(.65,.188),(.69,.211),(.736,.202)]),
}
def drawings(n,aspect,profile):
    # A drafting template determines the width in each of 16 elevations.
    a=np.arange(16)*np.pi/16
    t=(np.arange(n)+.5)*2*np.pi/n
    s=(np.cos(t[:,None])*np.cos(a)+aspect*np.sin(t[:,None])*np.sin(a)).max(0)/np.cos(np.pi/n)
    h=np.linspace(0,profile[-1][0],1025)
    half=np.interp(h,*zip(*profile))[:,None]*s[None,:]
    x=np.linspace(-1,1,3073,dtype=np.float32)
    return np.abs(x[None,None,:])<=half[:,:,None],h,x

def hull(mask,h,x,n,device):
    # Intersect the silhouette strips along radial rays. This stage receives
    # no authored widths, breakpoints or aspect ratios.
    m=torch.as_tensor(mask,device=device)
    d=torch.as_tensor(x,device=device)
    b=(m*d).amax(2)
    a=torch.arange(16,device=device)*math.pi/16
    rays=(torch.arange(n,device=device)+.5)*(2*math.pi/n)
    norm=torch.stack([a.cos(),a.sin()],1)
    # For rectangular plans the true corners are at different angles.
    if n==4 or n==8:
        ratio=(b[:,8]/b[:,0]).median()
        rays=torch.atan2(ratio*rays.sin(),rays.cos())
    dirs=torch.stack([rays.cos(),rays.sin()],1)
    proj=dirs@norm.T
    radii=(b[:,None,:]/proj.abs().clamp_min(1.e-6)).amin(-1)
    xy=(radii[:,:,None]*dirs).cpu().numpy()
    # Retain significant changes of slope in the measured silhouette.
    f=xy[:,:,0].max(1)
    curve=np.stack([h,f],1).astype('float32')
    pts=cv2.approxPolyDP(curve,.00085,False).reshape(-1,2)
    ids=np.unique(np.rint(pts[:,0]/h[-1]*(len(h)-1)).astype(int))
    rings=[[[round(float(u),5),round(float(v),5),round(float(h[i]),5)] for u,v in xy[i]] for i in ids]
    restored=torch.as_tensor(np.stack([np.interp(h,h[ids],xy[ids,j,k]) for j in range(n) for k in range(2)],1),device=device).float().reshape(len(h),n,2)
    predicted=d.abs()[None,None,:] <= (restored@norm.T).amax(1)[:,:,None]+1e-6
    return rings,round(float((predicted&m).sum()/(predicted|m).sum()),6)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--device',default='cuda')
    o=p.parse_args()
    o.dest.mkdir(exist_ok=True,parents=True)
    output={}
    for name,spec in designs.items():
        mask,h,x=drawings(*spec)
        rings,iou=hull(mask,h,x,spec[0],o.device)
        print(name,len(rings),iou,flush=True)
        output[name]=dict(rings=rings,iou=iou)
        views=np.hstack([cv2.resize(np.flipud(mask[:,i,480:-480]).astype('uint8')*255,(416,205),interpolation=cv2.INTER_AREA) for i in [0,2,4,8]])
        cv2.imwrite(str(o.dest/(name+'.png')),views)
    info=torch.cuda.get_device_name() if o.device=='cuda' else 'cpu'
    (o.dest/'hulls.json').write_text(json.dumps(dict(device=info,shapes=output)))
