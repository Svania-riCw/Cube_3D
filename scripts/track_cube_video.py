"""Detect moving cube faces over a whole video frame, then read rectified patches."""
import argparse
import sys
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'.cube-local/journey'))
import onnxruntime as ort

def candidates(net,rgb):
    h,w=rgb.shape[:2]
    s=min(h,w)
    views=[]
    for x,y in set((int(v*(w-s)),int(v*(h-s))) for v in (0.,.5,1.)):
        small=cv2.resize(rgb[y:y+s,x:x+s],(320,320),interpolation=cv2.INTER_AREA)
        z=net.run(None,{'rgb':small.transpose(2,0,1)[None].astype('f')/255})[0][0]
        for j in np.argsort(-z[4])[:32]:
            if z[4,j]<.13:
                break
            raw=z[5:,j].reshape(4,3)
            q=raw[:,:2].copy()
            if cv2.contourArea(q,oriented=True)<2200 or not cv2.isContourConvex(q):
                continue
            if q.min()<-10 or q.max()>330:
                continue
            length=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
            ratio=length.min()/length.max()
            if ratio<.35:
                continue
            q=q*(s/320)+np.float32([x,y])
            views.append((float(z[4,j]),ratio,q))
    used=[]
    for confidence,ratio,q in sorted(views,key=lambda v:-v[0]):
        center=q.mean(0)
        if any(np.linalg.norm(center-c)<np.sqrt(cv2.contourArea(q))*.48 for c in used):
            continue
        used.append(center)
        yield confidence,ratio,q


def extract(path,start,end):
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),options,providers=['CPUExecutionProvider'])
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Video is unavailable')
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    dst=np.float32([[0,0],[191,0],[191,191],[0,191]])
    for t in range(start,end):
        ok,frame=cap.read()
        if not ok:
            break
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        for score,ratio,q in candidates(net,rgb):
            patch=cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(q,dst),(192,192))
            yield t,score,ratio,q,patch
    cap.release()


if __name__=='__main__':
    import torch
    from cube_vlm import Reader
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('video',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--end',type=int,default=1800)
    ap.add_argument('--base',type=Path,default=ROOT/'.cube-local/cv3/qwen')
    args=ap.parse_args()
    if args.out.suffix not in ('.json','.npz') or args.out.resolve()==args.video.resolve():
        ap.error('Choose a separate .json report or .npz diagnostic file')
    if args.start<0 or args.end<=args.start:
        ap.error('Invalid frame range')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.32)
    rows=list(extract(args.video,args.start,args.end))
    print(args.start,args.end,len(rows),flush=True)
    if not rows:
        data=dict(t=np.array([],dtype=int))
    else:
        t,score,ratio,q,patch=map(np.array,zip(*rows))
        model=Reader(args.base,ROOT/'models/cube_vlm',size=192).cuda().eval()
        with torch.inference_mode():
            logits=torch.cat([model(x.cuda()).cpu() for x in torch.from_numpy(patch).split(24)]).numpy()
        data=dict(t=t,score=score,ratio=ratio,q=q,logits=logits,patch=patch[:,::2,::2])
        print('centers',np.bincount(logits[:,4].argmax(1),minlength=6))

    if args.out.suffix=='.npz':
        np.savez(args.out,**data)
    else:
        from fuse_cube_video import evaluate
        report=evaluate(data)
        args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        print('candidate' if report['result']['ok'] else report['result']['reason'])
