"""Request a two-face RGB frame on ambiguous scans. Pose and face IDs stay in the renderer."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from cube_vlm_data import sample
from spatial_views import POSES
from temporal_cube import Camera
from dense_camera import FaceReader,WEIGHTS,NeuralStream
from eval_dense_camera import Replay,ORDER
from recapture_dense_camera import attempt,rescan
from stress_dense_camera import render
from track_cube_video import ROOT,ort


def resolve(seed,reader,detector,cam,repeat):
    torch.manual_seed(seed)
    data,truth=render(seed,6)
    stream=Replay(reader)
    if repeat:
        answer=attempt(stream,reader,data['patch'])
        if answer:
            return dict(seed=seed,stage='initial',solved=True,correct=answer==truth,frames=stream.frames)
    for trial in range(1,4):
        if stream.edges.request:
            break
        attempt(stream,reader,rescan(seed,trial))
        if stream.solution or stream.edges.request:
            break
    face=stream.edges.request
    if stream.solution or not face:
        return dict(seed=seed,stage='faces',solved=bool(stream.solution),
                    correct=stream.solution['state']==truth if stream.solution else None)
    # Switch from pre-rectified observations to live detection for the requested view.
    stream.warped=NeuralStream.warped.__get__(stream)
    stream.read_cells=NeuralStream.read_cells.__get__(stream)
    stream.center=None
    images,_,_=sample(seed,test=True)
    atlas=torch.tensor(images).permute(0,3,1,2).reshape(6,3,96,96).transpose(0,1).reshape(1,3,576,96).float()
    shown=0
    # If glare or hand occlusion persists, revisit under a new light.
    poses=[p for p,(front,_) in enumerate(POSES) if front==ORDER.index(face)]
    for attempt_id,pose in enumerate(poses*3):
        if attempt_id and attempt_id%len(poses)==0:
            # rescan() deliberately scrambles face identity, so it cannot
            # supply a canonical atlas. Re-render each face at the same address.
            from train_neural_color_net import render_synthetic_warped_face
            import random
            rng=random.Random(seed+attempt_id)
            nr=np.random.default_rng(seed+attempt_id)
            images=np.stack([cv2.resize(render_synthetic_warped_face(
                rng,nr,labels.tolist(),palette_idx=4)[0],(96,96),interpolation=cv2.INTER_AREA)[:,:,::-1]
                for labels in sample(seed,test=True)[1]])
            atlas=torch.tensor(images).permute(3,0,1,2).reshape(1,3,576,96).float()
        for move in (1,2,3,4):
            rot=cam.mid[pose,move].expand(1,4,3,3)
            rgb=cam.render(atlas,rot,.22)[0].permute(0,2,3,1).byte().numpy()
            for frame in rgb:
                shown+=1
                stream.update(detector,frame)
                if stream.solution:
                    return dict(seed=seed,stage='adjacent',solved=True,correct=stream.solution['state']==truth,
                                shared_edge=bool(stream.solution.get('shared_edge')),frames=shown)
    return dict(seed=seed,stage='adjacent',solved=False,correct=None,frames=shown,
                votes=sum(map(len,stream.edges.rows.values())))


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    reader=FaceReader([WEIGHTS.parent/'camera_v4'/f'face{i}.pt' for i in range(3)])
    cam=Camera('cpu',320)
    rows=[]
    if args.count:
        for seed in range(args.start,args.start+args.count):
            rows.append(resolve(seed,reader,net,cam,True))
            if len(rows)%16==0 or len(rows)==args.count:
                print(len(rows),sum(r['correct'] is True for r in rows),
                      sum(r['correct'] is False for r in rows),flush=True)
                args.out.write_text(json.dumps(rows,indent=2)+'\n')
    for f in args.reports:
        data=json.loads(f.read_text())
        for row in data['rows']:
            if row['match'] is None:
                result=resolve(row['seed'],reader,net,cam,data['retry'])
                rows.append(result)
                print(result,flush=True)
                args.out.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('reports',type=Path,nargs='*')
    p.add_argument('--start',type=int,default=550000001)
    p.add_argument('--count',type=int,default=0)
    run(p.parse_args())
