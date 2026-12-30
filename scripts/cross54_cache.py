"""Frozen simulated image front end. True poses only saved as targets.
No legal-path decoding, face rotation search, or sticker correction.
"""
import os,time
from pathlib import Path
import cv2,numpy as np,torch
from spatial_cpu import VisionReader
from spatial_memory_data import sample_stickers,load_frozen,ViewTransformer,ViewTrack,VideoPose,Camera
from train_spatial_memory import CubeMemory
from cube_vlm_data import sample
from shared_camera_gpu import limit,usage

out=Path(os.environ['CROSS_CACHE'])
weights=Path('models/cube_vlm')
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
limit(13000)
torch.set_num_threads(1)
cv2.setNumThreads(1)
torch.manual_seed(553100+rank)
torch.backends.cuda.matmul.allow_tf32=True
start=time.monotonic()
print('loading frozen visual tower')
reader=VisionReader(Path('.cube-local/cv3/qwen'))
reader.visual.to(device='cuda',dtype=torch.bfloat16)
reader.mean=reader.mean.cuda()
reader.std=reader.std.cuda()
views=load_frozen(ViewTransformer(5120),weights/'handheld/views.pt')
motion=load_frozen(VideoPose(),weights/'temporal/pose.pt')
tracker=load_frozen(ViewTrack(),weights/'temporal/tracker.pt')
local=load_frozen(CubeMemory(True),weights/'spatial54/structured.pt')
cam=Camera('cuda')
inv=torch.tensor([0,2,1,4,3,6,5],device='cuda')

@torch.inference_mode()
def features(video):
    b,f=video.shape[:2]
    t=(f+1)//2
    pixels=video.flatten(0,1).permute(0,2,3,1).round().byte()
    parts=[]
    for x in pixels.split(256):
        merged,stack=reader.visual(reader.patchify(x).bfloat16(),grid_thw=reader.grid.repeat(len(x),1))
        parts.append(torch.cat([stack[0],merged],-1))
    tokens=torch.cat(parts).reshape(b,f,9,5120)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pose,action,_=views(tokens)
        code=views.view(views.patch(tokens[:,::2]).flatten(2))
        alt,turns,_=motion(video)
        a=turns.argmax(-1)
        relative=a.new_zeros(b,t,3)
        relative[:,1:,0]=inv[a]
        relative[:,:-1,2]=a
        index=2*torch.arange(t,device='cuda')[:,None]+torch.arange(-1,2,device='cuda')
        windows=video[:,index.clamp(0,f-1)].flatten(0,1)
        corners,visible=tracker(windows,relative.flatten(0,1))
    rgb=sample_stickers(windows.flatten(0,1),corners.flatten(0,1))
    vis=visible.view(b,t,3,9).sigmoid()
    vis[:,0,0]=vis[:,-1,2]=0
    h,logits,q,avg=local.observe(dict(rgb=rgb.reshape(b,t,3,9,25,3),code=code,visibility=vis))
    norm=q.sum(2).clamp_min(1e-5)
    prob=(logits.softmax(-1)*q).sum(2)/norm
    return {k:v.half() for k,v in dict(pose=pose,motion=alt,turns=turns,action=action,code=code,
            prob=prob,h=(h*q).sum(2)/norm,q=norm.squeeze(-1),avg=avg).items()}

def generate(name,seed,n,repeat=1):
    path=out/f'{name}-{rank}.pt'
    if path.exists():return
    chunks=[]
    for i in range(0,n,16):
        rows=[sample(seed+rank*10000+j,test=name=='test') for j in range(i,i+16)]
        imgs=torch.tensor(np.stack([x for x,y,m in rows]),device='cuda').permute(0,4,1,2,3).reshape(16,3,576,96).float()
        truth=torch.tensor(np.stack([y for x,y,m in rows])).reshape(16,54)
        for r in range(repeat):
            guided=bool(r%2) if repeat>1 else bool(i//16%2)
            video,ref,_=cam.make(imgs,16,hard=1.,prefer_unseen=guided)
            batch=features(video)
            chunks.append({k:v.cpu() for k,v in batch.items()}|dict(ref=ref.cpu(),truth=truth,guide=torch.full((16,),guided)))
        if i%128==0:print(name,i,n,round(time.monotonic()-start,1),usage())
    packed={k:torch.cat([x[k] for x in chunks]) for k in chunks[0]}
    torch.save(packed,path.with_suffix('.part'))
    path.with_suffix('.part').replace(path)
    print('saved',path,len(packed['ref']),round(time.monotonic()-start,1))
generate('val',127000000,64,2)
generate('train',128000000,512)
generate('test',129000000,128,2)
generate('extra',130000000,1024)
