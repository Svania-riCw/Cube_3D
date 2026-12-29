"""Two supervision tasks for rigid (no layer turns) cube videos and net hypotheses."""
import numpy as np
import torch
from torch.nn import functional as F
from cube_vlm_data import ORDER
from cube_topology import FACE_NORMALS, CANON_UP
from kociemba.pykociemba.facecube import FaceCube

NORMAL = np.array([FACE_NORMALS[f] for f in ORDER],float)
UP = np.array([CANON_UP[f] for f in ORDER],float)
RIGHT = np.cross(UP,NORMAL)
POSES = [(i,j) for i,n in enumerate(NORMAL) for j,u in enumerate(NORMAL) if n@u==0]
ACTIONS = ['still','yaw_left','yaw_right','pitch_up','pitch_down','roll_cw','roll_ccw']
EDGES,CORNERS = np.array(FaceCube.edgeFacelet),np.array(FaceCube.cornerFacelet)


def after(index,move):
    f,u = (NORMAL[j] for j in POSES[index])
    r = np.cross(u,f)
    n,v = [(f,u),(r,u),(-r,u),(-u,f),(u,-f),(f,-r),(f,r)][move]
    return POSES.index((int(np.argmax(NORMAL@n)),int(np.argmax(NORMAL@v))))


def camera_grid(pose,tilt,pan,roll,scale,size=128):
    """Perspective rays hit the nearest plane of the same textured unit cube."""
    f,u = (NORMAL[j] for j in POSES[pose])
    r = np.cross(u,f)
    view = f+tilt*u+pan*r
    view /= np.linalg.norm(view)
    right = np.cross(u,view)
    right /= np.linalg.norm(right)
    up = np.cross(view,right)
    right,up = np.cos(roll)*right+np.sin(roll)*up, np.cos(roll)*up-np.sin(roll)*right
    axis = (np.arange(size)+.5)/size*2-1
    x,y = np.meshgrid(axis,-axis)
    eye = 6*view
    ray = -eye+(x[...,None]*right+y[...,None]*up)*scale
    near=np.where(eye>=0,1.,-1.)
    with np.errstate(divide='ignore',invalid='ignore'):
        a,b=(near-eye)/ray,(-near-eye)/ray
    t=np.minimum(a,b).max(-1)
    hit=t<=np.maximum(a,b).min(-1)
    point=eye+ray*t[...,None]
    face=(point@NORMAL.T).argmax(-1)
    u=(point*RIGHT[face]).sum(-1)
    v=-(point*UP[face]).sum(-1)
    return np.stack([np.where(hit,u,4),np.where(hit,(v+2*face+1)/6-1,4)],-1).astype('f')


class Motion:
    title = 'motion'
    grid = (4,8)
    prompt = 'Two consecutive views of a rigid cube. Identify front and up in each view and the rotation between views.'
    classes = [24,24,7]

    def __init__(self,device):
        self.turns=torch.tensor([[after(i,j) for j in range(7)] for i in range(24)],device=device)
        self.difficulty=0.15
        self.banks=[]
        for seed in [657,929,5230]:
            rng=np.random.default_rng(seed)
            arr=[]
            for i in range(24):
                # Every pose must occur at the same camera angles. Otherwise
                # a model can identify the camera template instead of the cube.
                if seed==657:
                    rng=np.random.default_rng(seed)
                for j in range(32 if seed==657 else 6):
                    # Always two or three faces visible. A single front face cannot determine up.
                    arr.append(camera_grid(i,rng.uniform(.27,.54),rng.uniform(.23,.48)*(-1 if j%2 else 1),
                                           rng.uniform(-.21,.21),rng.uniform(1.63,1.94)))
            self.banks.append(torch.from_numpy(np.stack(arr)).to(device))
        self.eval_bank=1

    def make(self,x,y,testing=False):
        n=len(x)
        def rnd(k):return torch.randint(k,(n,),device=x.device)
        p,action=rnd(24),rnd(7)
        q=self.turns[p,action]
        bank=self.banks[self.eval_bank if testing else 0]
        count=len(bank)//24
        grid=torch.cat([bank[count*p+rnd(count)],bank[count*q+rnd(count)]],2)
        # Both views use the same textures, observed with different camera poses.
        atlas=x.permute(0,4,1,2,3).reshape(n,3,-1,x.shape[3]).float()
        img=F.grid_sample(atlas,grid,align_corners=False)
        bg=torch.rand(n,3,1,1,device=x.device)*95+15
        img=torch.where(grid[...,0].unsqueeze(1)>1.1,bg,img)
        # Finger-shaped foreground at an edge of either frame. Never use the
        # visibility mask as an input feature or to disclose the true pose.
        dev=img.device
        def rnd01():return torch.rand(n,1,1,device=dev)
        severity=.62 if testing else self.difficulty
        u=torch.arange(256,device=dev)[None,None,:]
        v=torch.arange(128,device=dev)[None,:,None]
        tip=(rnd01()>.5)*128+18+rnd01()*92
        spread=7+9*rnd01()
        t=torch.where(rnd01()>.5,v,127-v)
        dist=((u-tip-.14*(t-24))/spread).square()+((t-6)/(24+44*rnd01())).square()
        alpha=((1.07-dist)*12).clamp(0,1)*(rnd01()<severity)
        skin=(torch.tensor([211.,149.,113.],device=dev)[None,:,None,None]*(.64+.47*rnd01()[:,None]))
        img=img*(1-alpha[:,None])+skin*alpha[:,None]
        blur=F.avg_pool2d(img,(1,5),stride=1,padding=(0,2))
        img=torch.where((rnd01()<severity*.32)[:,None],blur,img)
        return img.permute(0,2,3,1).byte(),torch.stack([p,q,action],1)


class Logic:
    title = 'logic'
    grid = (8,6)
    prompt = 'Inspect a cube hypothesis. Top four rows are ordered edge pairs. Bottom four are clockwise corner triples. Identify invalid pieces and judge the assembly.'
    classes = [2]+[2]*20

    def __init__(self,device):
        self.groups=[torch.tensor(t,device=device) for t in (EDGES,CORNERS)]
        self.slots=torch.cat([t.flatten() for t in self.groups])
        tables=[]
        for group in (EDGES,CORNERS):
            m=group.shape[1]
            table=np.full(6**m,-1)
            for i,colors in enumerate(group//9):
                for k in range(m):
                    table[np.roll(colors,k)@(6**np.arange(m))]=i
            tables.append(torch.tensor(table,device=device))
        self.tables=tables
        permutations=[np.arange(54)]
        for face in range(6):
            for k in (1,2,3):
                p=np.arange(54).reshape(6,3,3)
                p[face]=np.rot90(p[face],k).copy()
                permutations.append(p.flatten())
        self.permutations=torch.tensor(np.stack(permutations),device=device)

    def make(self,x,y,testing=False):
        n=len(x)
        assert x.shape[2]==96
        # Rotate one face of the proposed net. Equivalent rotations of a
        # symmetric face are positives. The model never sees the permutation.
        turn=torch.randint(1,19,(n,),device=x.device)
        turn[torch.rand(n,device=x.device)<.45]=0
        perm=self.permutations[turn]
        batch=torch.arange(n,device=x.device)[:,None]
        patches=x.reshape(n,6,3,32,3,32,3).permute(0,1,2,4,3,5,6).reshape(n,54,32,32,3)
        pixels=patches[batch,perm[:,self.slots]].reshape(n,8,6,32,32,3)
        image=pixels.permute(0,1,3,2,4,5).reshape(n,256,192,3)
        original=y.reshape(n,54)
        candidate=original[batch,perm]
        matched=(candidate==original).all(1)
        valid=[]
        for slots,table in zip(self.groups,self.tables):
            colors=candidate[:,slots]
            idx=table[(colors*(6**torch.arange(colors.shape[2],device=x.device))).sum(2)]
            unique=(idx[:,:,None]==idx[:,None,:]).sum(2)==1
            valid.append((idx>=0)&unique)
        return image,torch.cat([matched[:,None],*valid],1).long()
