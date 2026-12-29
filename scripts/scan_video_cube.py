"""Scan synthetic full-frame clips. All inference inputs are pixels, with no pose side channel."""
import argparse
import zlib
import cv2
from pathlib import Path
import numpy as np
import torch
from cube_vlm import Reader
from temporal_cube import VideoPose, smooth_path, tables
from train_view_track import ViewTrack
from simulate_free_spin import render, DST


def trained(model,weights):
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return model.cuda().eval()


class Scanner:
    def __init__(self,base,colors,temporal,geometry):
        self.video=trained(VideoPose(),temporal)
        self.geometry=trained(ViewTrack(),geometry)
        self.reader=Reader(base,colors,size=192).cuda().eval()
        self.trans=torch.tensor(tables()[1],device='cuda')
        self.rev=torch.tensor([0,2,1,4,3,6,5],device='cuda')

    @torch.inference_mode()
    def read(self,frames,extra_views=None):
        """Odd-length sequence, sampled at the rig's keyframe / midpoint cadence."""
        assert len(frames)%2==1 and len(frames)>=3
        tiny=np.stack([cv2.resize(f,(96,96),interpolation=cv2.INTER_AREA) for f in frames])
        x=torch.from_numpy(tiny).cuda().permute(0,3,1,2)
        pose,action,center=self.video(x[None])
        path,moves=smooth_path(pose,action,self.trans)
        k=len(path[0])
        # The first and last outside views are padded only to keep dimensions;
        # give them zero weight below.
        ids=np.clip(2*np.arange(k)[:,None]+np.arange(-1,2),0,len(frames)-1)
        relative=torch.zeros((k,3),device='cuda',dtype=torch.long)
        relative[1:,0]=self.rev[moves[0]]
        relative[:-1,2]=moves[0]
        quads,vis=self.geometry(x[torch.from_numpy(ids).cuda()],relative)
        quads=(quads.cpu().numpy()+1)*np.float32([frames[0].shape[1],frames[0].shape[0]])/2
        visibility=vis.sigmoid().cpu().numpy()
        visibility[0,0]=visibility[-1,2]=0
        if extra_views and any(extra_views):
            # Read additional near-frontal views with zero relative motion.
            owners,slots=map(np.asarray,zip(*[(i,j) for i,row in enumerate(extra_views) for j in range(len(row))]))
            extra=[im for row in extra_views for im in row]
            tiny=np.stack([cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA) for im in extra])
            batch=torch.from_numpy(tiny).cuda().permute(0,3,1,2)
            additional,vis=self.geometry(batch[:,None].expand(-1,3,-1,-1,-1),
                                         relative.new_zeros((len(extra),3)))
            pad=max(map(len,extra_views))
            quads=np.pad(quads,((0,0),(0,pad),(0,0),(0,0)))
            visibility=np.pad(visibility,((0,0),(0,pad),(0,0)))
            quads[owners,3+slots]=(additional[:,1].cpu().numpy()+1)*np.float32([frames[0].shape[1],frames[0].shape[0]])/2
            visibility[owners,3+slots]=vis[:,1].sigmoid().cpu().numpy()
        views=[]
        locations=[]
        for i,row in enumerate(ids):
            images=[frames[t] for t in row]
            if extra_views:
                images+=extra_views[i]
            for j,img in enumerate(images):
                q=quads[i,j].astype('f')
                if not cv2.isContourConvex(q) or cv2.contourArea(q)<1100:
                    visibility[i,j]=0
                locations.append((i,j))
                H=cv2.getPerspectiveTransform(q,DST)
                views.append(cv2.warpPerspective(img,H,(192,192)))
        patches=torch.from_numpy(np.stack(views))
        logits=torch.cat([self.reader(part.cuda()).cpu() for part in patches.split(24)])
        scores=np.zeros((*visibility.shape,6),dtype=np.float32)
        scores[tuple(zip(*locations))]=logits.numpy()
        return dict(pose=pose[0].cpu().numpy(),action=action[0].cpu().numpy(),
                    center=center[0].cpu().numpy(),path=path[0].cpu().numpy(),moves=moves[0].cpu().numpy(),
                    scores=scores,visibility=visibility,quads=quads)


def scan_clip(scanner,timing,raw,extra_count=2):
    """Read an RGB clip without a prescribed frame rate or pose metadata."""
    from cube_cadence import retime
    extra=None
    if extra_count:
        indices,additional=retime(timing,raw,extra_count)
        extra=[[raw[t] for t in row] for row in additional]
    else:
        indices=retime(timing,raw)
    scores=scanner.read([raw[j] for j in indices],extra) if len(indices)>=3 else {}
    scores.update(indices=np.array(indices,dtype=int),frame_count=len(raw))
    return scores


def scan(args):
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.32)
    scanner=Scanner(args.base,args.colors,args.temporal,args.geometry)
    textures=np.load(args.data/'test.npy',mmap_mode='r')
    if args.cadence:
        from cube_cadence import Cadence
        timing=trained(Cadence(),args.cadence)
    args.out.mkdir(parents=True,exist_ok=True)
    for i in range(args.start,args.end):
        if args.cadence:
            def capture(count):
                return list(render(textures[i],np.random.default_rng(args.seed+i),
                                   variable=True,stress=args.stress,poses=count))
            raw=capture(22)
            scores=scan_clip(scanner,timing,raw,args.extra)
            if args.extend:
                from temporal_reconstruction import reconstruct
                first=reconstruct(scores) if 'scores' in scores else dict(ok=False,reason='no_views')
                if not first['ok']:
                    # The virtual operator keeps turning the SAME cube. No new
                    # scramble, pose hint or ground-truth feedback is available.
                    longer=capture(32)
                    assert all(np.array_equal(a,b) for a,b in zip(raw,longer)) and len(longer)>len(raw)
                    np.savez(args.out/f'{i:04d}.initial.npz',**scores,atlas_crc=zlib.crc32(textures[i]))
                    scores=scan_clip(scanner,timing,longer,args.extra)
                    scores.update(initial_reason=first['reason'],initial_frames=len(raw))
                scores.update(extended=not first['ok'])
            scores.update(render_seed=args.seed+i,stress=args.stress,extra=args.extra)
        else:
            observations=list(render(textures[i],np.random.default_rng(47849+i)))
            scores=scanner.read(observations)
            scores.update(indices=np.arange(len(observations)),frame_count=len(observations))
        scores.update(atlas_crc=zlib.crc32(textures[i]))
        np.savez(args.out/f'{i:04d}.tmp.npz',**scores)
        (args.out/f'{i:04d}.tmp.npz').replace(args.out/f'{i:04d}.npz')
        print(i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['base','colors','temporal','geometry','data','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--cadence',type=Path)
    p.add_argument('--extra',type=int,default=0,choices=range(4))
    p.add_argument('--seed',type=int,default=82849)
    p.add_argument('--stress',action='store_true')
    p.add_argument('--extend',action='store_true',help='If ambiguous, observe ten further poses once.')
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--end',type=int,required=True)
    args=p.parse_args()
    if not args.cadence and (args.extend or args.extra or args.stress):
        p.error('--extend, --stress and --extra require --cadence')
    scan(args)
