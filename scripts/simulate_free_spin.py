"""Closed-loop simulated rigid-cube scan. Renderer metadata never reaches the recognizer."""
import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from cube_vlm_data import ROOT, ORDER
from cube_vlm import Reader, data
from spatial_views import NORMAL, UP, RIGHT, POSES, after
from cube_model import SOLVED_STATE, apply_moves
from vlm_cube_decode import free_spin

sys.path.append(str(ROOT/'.cube-local/journey'))
import onnxruntime as ort

SIDE=320
DST=np.float32([[0,0],[191,0],[191,191],[0,191]])


def trajectory(rng,poses=22):
    p=int(rng.integers(24))
    # Keep all revisits. The camera operator gives less frequently shown sides priority.
    counts=np.zeros(6)
    for _ in range(poses):
        f,u=POSES[p]
        counts[f]+=1
        right=np.cross(NORMAL[u],NORMAL[f])
        yield np.stack([right,NORMAL[u],NORMAL[f]])
        choices=[after(p,k) for k in range(1,7)]
        weights=np.exp(-counts[[POSES[q][0] for q in choices]])
        p=rng.choice(choices,p=weights/weights.sum())


def render(textures,rng,labels=None,variable=False,stress=False,poses=22):
    background=np.linspace([35,57,77],[105,120,117],SIDE)[:,None,:]
    background=np.broadcast_to(background,(SIDE,SIDE,3)).astype('uint8')
    if stress:
        scene=np.random.default_rng(rng.integers(2**32))
        clutter=cv2.resize(scene.integers(25,195,(9,12,3),dtype=np.uint8),(SIDE,SIDE))
        background=cv2.addWeighted(background,.35,clutter,.65,0)
        remaining=0
    last=None
    for pose in trajectory(rng,poses):
        if labels is not None:
            labels.append(POSES.index((int(np.argmax(NORMAL@pose[2])),int(np.argmax(NORMAL@pose[1])))))
        mat=Rotation.from_rotvec(rng.uniform([-.22,-.25,-.16],[.22,.25,.16])).as_matrix()@pose
        views=[mat] if last is None else [Slerp([0.,1.],Rotation.from_matrix([last,mat]))([.5]).as_matrix()[0],mat]
        if variable:
            if last is not None:
                # Independent dwell times and ease-in / ease-out, including reversals.
                fractions=np.linspace(0.,1.,int(rng.integers(5,11)))[1:-1]
                fractions=fractions**rng.uniform(.72,1.4)
                views=list(Slerp([0.,1.],Rotation.from_matrix([last,mat]))(fractions).as_matrix())
            else:
                views=[]
            views.extend([mat]*int(rng.integers(1,5)))
        last=mat
        for r in views:
            im=background.copy()
            zoom=rng.uniform(445,515)
            shift=rng.uniform(-10,10,2)
            for face in range(6):
                if 6*(NORMAL[face]@r[2])<=1:
                    continue
                n,u,v=NORMAL[face],UP[face],RIGHT[face]
                world=np.stack([n+u-v,n+u+v,n-u+v,n-u-v])
                screen=world@r.T
                xy=160+shift+zoom*screen[:,:2]*[1,-1]/(6-screen[:,2:])
                warp=cv2.getPerspectiveTransform(DST,xy.astype('f'))
                cv2.warpPerspective(textures[face],warp,(SIDE,SIDE),dst=im,borderMode=cv2.BORDER_TRANSPARENT)
                cv2.polylines(im,[np.int32(xy)],True,(16,17,18),3,cv2.LINE_AA)
            if stress:
                if remaining==0:
                    remaining=int(scene.integers(3,10))
                    fingers=[]
                    if scene.random()<.6:
                        left=scene.random()<.5
                        base=int(scene.integers(95,231))
                        for j in range(int(scene.integers(1,4))):
                            end=int(scene.integers(75,158))
                            fingers.append(((0 if left else SIDE,base+28*j),
                                           (end if left else SIDE-end,base+28*j-26)))
                remaining-=1
                for a,b in fingers:
                    cv2.line(im,a,b,(205,145,105),32,cv2.LINE_AA)
            elif rng.random()<.46:
                # Several overlapping fingers. The detector receives only RGB.
                left=rng.random()<.5
                base=int(rng.integers(115,270))
                for j in range(int(rng.integers(1,4))):
                    end=int(rng.integers(72,148))
                    c=(int(rng.integers(178,225)),139,102)
                    cv2.line(im,(0 if left else SIDE,base+27*j),(end if left else SIDE-end,base+27*j-26),c,29,cv2.LINE_AA)
            if r is not mat:
                im=cv2.blur(im,(9,3))
            yield im


def detect(model,image):
    raw=image.transpose(2,0,1)[None].astype('f')/255
    pred=model.run(None,{'rgb':raw})[0][0]
    item=pred[:,pred[4].argmax()]
    if item[4]<.35:
        return None
    points=item[5:].reshape(4,3)[:,:2].copy()
    if not cv2.isContourConvex(points) or cv2.contourArea(points)<3500:
        return None
    sides=np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)
    if sides.min()<sides.max()*.61 or points.min()<0 or points.max()>=SIDE:
        return None
    patch=cv2.warpPerspective(image,cv2.getPerspectiveTransform(points,DST),(192,192))
    return patch,float(item[4])*sides.min()/sides.max()


def observe(logits,quality,prior=None,review=None,retry=False):
    # Keep the best view of each centre, letting later views replace poor observations.
    by_center={}
    last=None
    history=[]
    alternates=[[] for _ in range(6)]
    for idx,(score,q) in enumerate(zip(logits,quality)):
        prob=score.softmax(1)
        conf=prob.max(1).values
        center=int(prob[4].argmax())
        rank=float(conf.mean()+.32*conf.min()+.24*q)
        if prior is not None:
            rank+=.09*float(prior[idx,center])
        if conf[4]<.78:
            continue
        alternates[center].append((rank,idx))
        if rank<=by_center.get(center,(-1,))[0]:
            continue
        by_center[center]=(rank,idx)
        chosen=[by_center[i][1] if i in by_center else None for i in range(6)]
        history.append(dict(frame=idx,chosen=chosen))
        if len(by_center)==6:
            last=free_spin(logits[chosen].numpy())
            if last['ok']:
                if review is not None:
                    last['consistency']=review(chosen,last)
                    if last['consistency']<.25:
                        last={'ok':False,'error':'inconsistent observed patches'}
                        continue
                return last,history
    # A confident but occluded sticker can outrank a clean view. Ask alternate
    # views for corroboration, and abstain if two distinct legal states survive.
    if retry and len(by_center)==6:
        candidates={}
        for face,options in enumerate(alternates):
            for _,j in sorted(options,reverse=True)[1:3]:
                other=chosen.copy()
                other[face]=j
                guess=free_spin(logits[other].numpy())
                if not guess['ok']:
                    continue
                if review is not None and review(other,guess)<.25:
                    continue
                candidates[guess['state']]=(guess,other)
        if len(candidates)==1:
            guess,other=next(iter(candidates.values()))
            history.append(dict(frame=len(logits)-1,chosen=other))
            return guess,history
    return last or dict(ok=False),history


def thumbnail(image):
    ok,buf=cv2.imencode('.jpg',image[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,85])
    assert ok
    return 'data:image/jpeg;base64,'+base64.b64encode(buf).decode()


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.48 if args.spatial else .24)
    review=None
    if args.spatial:
        from spatial_review import SpatialReview
        review=SpatialReview(args.model,args.spatial)
    reader=Reader(args.model,args.adapter,size=192).cuda().eval()
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    pose=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),options,providers=['CPUExecutionProvider'])
    x,y=data(args.data,'test')
    args.out.mkdir(parents=True,exist_ok=True)
    counts=dict(cubes=0,frames=0,detected=0,verified_on_truth=0,wrong_solution=0,needs_rescan=0)
    for i in range(args.offset,min(args.offset+args.count,len(x)//6)):
        stream=list(render(x[6*i:6*i+6].numpy(),np.random.default_rng(47849+i)))
        found=[]
        for t,image in enumerate(stream):
            det=detect(pose,image)
            if det is not None:
                found.append((t,*det))
        counts['cubes']+=1
        counts['frames']+=len(stream)
        counts['detected']+=len(found)
        result={'ok':False}
        history=[]
        if found:
            subset=torch.from_numpy(np.stack([item[1] for item in found]))
            scores=torch.cat([reader(batch.cuda()).cpu() for batch in subset.split(16)])
            prior=review.pose_score(stream,found) if review else None
            check=(lambda chosen,proposal:review.assess(subset,chosen,proposal)) if review else None
            result,history=observe(scores,[item[2] for item in found],prior,check,retry=bool(review or args.retry))
            if args.cache:
                # Only observations are cached. Evaluation labels remain separate.
                args.cache.mkdir(parents=True,exist_ok=True)
                np.savez(args.cache/f'{i:04d}.tmp.npz',scores=scores.numpy(),
                         quality=np.array([item[2] for item in found]),frames=np.array([item[0] for item in found]),
                         crops=subset.numpy(),prior=prior.numpy() if review else np.zeros((len(found),6)))
                (args.cache/f'{i:04d}.tmp.npz').replace(args.cache/f'{i:04d}.npz')
        # No state, corners, labels, frame index or pose passed from renderer to recognition.
        truth=''.join(ORDER[j] for j in y[i*6:i*6+6].flatten().tolist())
        if not result['ok']:
            counts['needs_rescan']+=1
        elif apply_moves(truth,result['moves'])!=SOLVED_STATE:
            counts['wrong_solution']+=1
        else:
            counts['verified_on_truth']+=1
            if counts['verified_on_truth']==1:
                stop=history[-1]['frame']+1
                example=dict(index=i,frames=[thumbnail(frame) for frame in stream[:found[stop-1][0]+1]],detections=[
                    dict(t=t,colors=''.join(ORDER[j] for j in pred.argmax(1).tolist()))
                    for (t,_,_),pred in zip(found[:stop],scores)],history=history,result=result)
                (args.out/'replay.json').write_text(json.dumps(example))
        with (args.out/'trials.jsonl').open('a') as log:
            print(json.dumps(dict(index=i,detected=len(found),result=result,
                    verified=bool(result['ok'] and apply_moves(truth,result['moves'])==SOLVED_STATE),
                    history=history),ensure_ascii=False),file=log)
        if i%4==0:
            (args.out/'partial.json').write_text(json.dumps(counts,indent=2))
            print(i,counts,flush=True)
    (args.out/'metrics.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(counts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['model','adapter','data','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--spatial',type=Path,help='Run directory with trained motion and logic adapters')
    p.add_argument('--retry',action='store_true',help='Also try alternate views without spatial adapters')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--count',type=int,default=64)
    main(p.parse_args())
