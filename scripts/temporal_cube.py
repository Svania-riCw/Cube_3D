"""Rigid-turn video model and GPU ray caster. No piece moves during capture."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F
from spatial_views import POSES, NORMAL, UP, RIGHT, after


def tables():
    frames = np.stack([np.stack([np.cross(NORMAL[u], NORMAL[f]), NORMAL[u], NORMAL[f]])
                       for f, u in POSES])
    nxt = np.array([[after(p,a) for a in range(7)] for p in range(24)])
    turn = frames[nxt] @ frames[:,None].transpose(0,1,3,2)
    half = Rotation.from_rotvec(Rotation.from_matrix(turn.reshape(-1,3,3)).as_rotvec()*.5)
    mid = half.as_matrix().reshape(24,7,3,3) @ frames[:,None]
    return frames, nxt, mid


class Camera:
    """Render legal walks with variable focal length, hand occlusion and half-turn frames."""
    def __init__(self,device,size=96):
        self.device=device
        self.size=size
        def t(a): return torch.as_tensor(a,dtype=torch.float32,device=device)
        frames,nxt,mid=tables()
        self.poses=t(frames)
        self.trans=torch.as_tensor(nxt,device=device)
        self.mid=t(mid)
        self.front=torch.tensor([p[0] for p in POSES],device=device)
        self.up,self.right=t(UP),t(RIGHT)
        self.sides=torch.tensor([[4,1],[3,0],[5,2]],device=device)
        y,x=torch.meshgrid(*(torch.linspace(-1,1,size,device=device),)*2,indexing='ij')
        self.x,self.y=x,y
        self.rays=torch.stack([x,-y,torch.zeros_like(x)],-1).reshape(1,-1,3)
        self.eye=t([0,0,6])
        self.identity=torch.eye(3,device=device)

    @torch.no_grad()
    def make(self,atlas,length,hard=.5,project=False,phase=False,prefer_unseen=False):
        dev=self.device
        b=len(atlas)
        def rand(*shape):return torch.rand(shape,device=dev)
        p=torch.randint(24,(b,),device=dev)
        pos=[p]
        moves=[]
        rotations=[self.poses[p]]
        if prefer_unseen:
            visits = torch.zeros(b, 6, device=dev)
        for i in range(length-1):
            act=torch.randint(1,7,(b,),device=dev)
            act=torch.where(rand(b)<.10,0,act)
            if prefer_unseen:
                visits.scatter_add_(1, self.front[p, None], torch.ones(b, 1, device=dev))
                costs = visits.gather(1, self.front[self.trans[p, 1:]])
                # Sample a legal turn with a preference for rarely shown faces.
                noise = -torch.empty_like(costs).exponential_().log()
                act = (noise - costs).argmax(1) + 1
            rotations.append(self.mid[p,act])
            p=self.trans[p,act]
            pos.append(p)
            rotations.append(self.poses[p])
            moves.append(act)
        return self.render(atlas, torch.stack(rotations, 1), hard, phase, project, pos, moves)

    @torch.no_grad()
    def render(self, atlas, rotations_batch, hard, phase=False, project=False, pos=None, moves=None):
        dev=self.device
        b,frames=rotations_batch.shape[:2]
        n=b*frames
        def rand(*shape):return torch.rand(shape,device=dev)
        r=rotations_batch.reshape(n,3,3)
        # Small additional camera rotations are independent of cube identity.
        angle=(rand(n,3)*2-1)*(.13+.18*hard)
        if phase:
            # Random progress through a rigid quarter turn. The learning
            # target is based on the rendered camera, not on frame number.
            assert frames==1
            main=F.one_hot(torch.randint(3,(b,),device=dev),3)
            angle=angle*.79+main*(rand(b,1)-.5)*(torch.pi/2)
        a,beta,c=angle.unbind(1)
        zero=torch.zeros_like(a)
        K=torch.stack([zero,-c,beta,c,zero,-a,-beta,a,zero],1).reshape(n,3,3)
        theta=angle.norm(dim=1).view(-1,1,1).clamp_min(1e-6)
        r=(self.identity+K*(theta.sin()/theta)+(K@K)*((1-theta.cos())/theta.square()))@r
        eye=6*r[:,2:3]
        shift=(rand(n,1,3)-.5)*.26
        shift[:,:,2]=0
        scale=1.72+rand(n,1,1)*.55
        rays=(self.rays*scale+shift-self.eye)@r
        ta=(-1-eye)/rays
        tb=(1-eye)/rays
        near,axis=torch.minimum(ta,tb).max(-1)
        far=torch.maximum(ta,tb).amin(-1)
        hit=(near<far)&(near>0)
        points=eye+rays*near.unsqueeze(2)
        sign=points.gather(-1,axis.unsqueeze(-1)).squeeze(-1)>0
        face=self.sides[axis,sign.long()]
        u=(points*self.right[face]).sum(-1)
        v=-(points*self.up[face]).sum(-1)
        grid=torch.stack([u,(v+2*face+1)/6-1],-1)
        s=self.size
        img=F.grid_sample(atlas,grid.view(b,-1,s,2),align_corners=False)
        img=img.view(b,3,-1,s,s).transpose(1,2).reshape(n,3,s,s)
        outline=(torch.maximum(u.abs(),v.abs())>.978).view(n,1,s,s)
        img=torch.where(outline,torch.full_like(img,14),img)
        bg=rand(b,3,1,1)*112+24
        bg=bg.repeat_interleave(frames,0)+(self.y[None,None]+1)*rand(n,1,1,1)*31
        img=torch.where(hit.view(n,1,s,s),img,bg)
        img=img*(.87+rand(n,3,1,1)*.26)
        # Cylindrical fingertips enter from either side, with variable width and reach.
        x=self.x*torch.where(rand(n,1,1)<.5,1.,-1.)
        y=self.y-rand(n,1,1)*1.55+.8+x*(rand(n,1,1)-.5)*.85
        reach=rand(n,1,1)*(.44+.34*hard)-.69
        thickness=.055+rand(n,1,1)*.095
        gap=torch.where(rand(n,1,1)<.36,thickness*2.1,3.)
        d=(x-reach).clamp_min(0).square()+torch.minimum(y.abs(),(y-gap).abs()).square()
        mask=((thickness.square()-d)*600).clamp(0,1)*(rand(n,1,1)<(.22+.48*hard))
        skin=rand(n,1,1,1)*75+115
        skin=skin*img.new_tensor([1.,.73,.56])[None,:,None,None]
        img=torch.lerp(img,skin,mask[:,None])
        blur=F.avg_pool2d(img,(1,5),1,(0,2))
        img=torch.where(rand(n,1,1,1)<.10+.18*hard,blur,img)
        seq=img.clamp(0,255).view(b,-1,3,s,s)
        if phase:
            traces=(r.flatten(1)@self.poses.flatten(1).T).amax(1)
            # Geodesic distance to the closest of all 24 cube orientations.
            distance=torch.acos(((traces-1)*.5).clamp(-1,1))
            return seq[:,0],torch.cos(4*distance.clamp_max(torch.pi/4))
        if project:
            # Provide supervised projections only during training. The central
            # physical face is in camera order, even when it is rolled 90°.
            assert frames==5
            corners=seq.new_tensor([[-1,1,1],[1,1,1],[1,-1,1],[-1,-1,1]])
            yy,xx=torch.meshgrid(*(torch.linspace(-2/3,2/3,3,device=dev),)*2,indexing='ij')
            centers=torch.stack([xx,-yy,torch.ones_like(xx)],-1).view(9,3)
            world=torch.cat([corners,centers])[None]@rotations_batch[:,2]
            view=world[:,None]@r.view(b,5,3,3)[:,1:4].transpose(-1,-2)
            xy=view[...,:2]*6/(6-view[...,2:])
            xy=(xy-shift.view(b,5,1,3)[:,1:4,:,:2])/scale.view(b,5,1,1)[:,1:4]
            xy=xy*seq.new_tensor([1.,-1.])
            # Average obstruction over an area, not just a single pixel.
            occult=F.avg_pool2d(mask[:,None],9,1,4).view(b,5,1,s,s)[:,1:4]
            hidden=F.grid_sample(occult.reshape(-1,1,s,s),xy[:,:,4:].reshape(-1,9,1,2),
                                 align_corners=True).reshape(b,3,9)
            visible=(1-hidden)*(xy[:,:,4:].abs().amax(-1)<.97)
            inverse=torch.tensor([0,2,1,4,3,6,5],device=dev)
            relative=torch.stack([inverse[moves[0]],torch.zeros_like(moves[0]),moves[1]],1)
            return seq[:,1:4],xy[:,:,:4],visible,relative
        if pos is None:
            return seq
        return seq,torch.stack(pos,1),torch.stack(moves,1)


def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class VideoPose(nn.Module):
    """Each prediction uses the full clip, including intermediate images and revisits."""
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),conv(48,48),
                               conv(48,64,3,2),conv(64,64),conv(64,96,3,2),
                               conv(96,96),conv(96,128,3,2))
        self.pool=nn.Sequential(nn.Flatten(),nn.Linear(128*3*3,256),nn.LayerNorm(256),nn.SiLU())
        self.gru=nn.GRU(256,160,2,batch_first=True,bidirectional=True,dropout=.08)
        self.pose=nn.Linear(320,24)
        self.center=nn.Linear(256,6)
        self.action=nn.Sequential(nn.Linear(320*3,192),nn.SiLU(),nn.Linear(192,7))

    def forward(self,clip):
        b,t=clip.shape[:2]
        x=(clip.flatten(0,1).float()/127.5-1).contiguous(memory_format=torch.channels_last)
        code=self.pool(self.cnn(x)).reshape(b,t,-1)
        with torch.autocast(device_type=clip.device.type,enabled=False):
            h,_=self.gru(code.float())
        turns=self.action(torch.cat([h[:,:-2:2],h[:,1::2],h[:,2::2]],-1))
        return self.pose(h[:,::2]).float(),turns.float(),self.center(code[:,::2]).float()


def smooth_path(pose,action,trans):
    """Max-sum decode over 24 rigid poses. Repeated frames allow a stationary transition."""
    score=pose[:,0].log_softmax(-1)
    if pose.size(1) == 1:
        path = score.argmax(-1, keepdim=True)
        return path, path[:, :0]
    choices=[]
    # For each destination enumerate seven possible predecessors.
    inverse=trans.argsort(0)
    prior=action.log_softmax(-1)
    for k in range(action.size(1)):
        candidates=score[:,inverse]+prior[:,k,None,:]
        score,which=candidates.max(-1)
        choices.append(which)
        score=score+pose[:,k+1].log_softmax(-1)
    p=score.argmax(-1)
    path=[p]
    moves=[]
    for which in reversed(choices):
        a=which.gather(1,p[:,None]).squeeze(1)
        moves.append(a)
        p=inverse[p,a]
        path.append(p)
    return torch.stack(path[::-1],1),torch.stack(moves[::-1],1)
