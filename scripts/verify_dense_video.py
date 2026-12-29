"""Run the full detector and face model from raw video, without a known scramble."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from dense_camera import RecoveryStream,NeuralStream,FaceReader,WEIGHTS
from real_sticker_data import trials,DIAG,TRAIN,VAL,TEST
from track_cube_video import ROOT,ort
from stream_cube import Stream


def infer(net,path,reader,rate,offset,stream_type=NeuralStream):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Video not readable')
    stream=stream_type(reader)
    due=offset*1000/rate
    coverage={}
    try:
        while cap.grab():
            stamp=cap.get(cv2.CAP_PROP_POS_MSEC)
            if stamp<due: continue
            due=max(due+1000/rate,stamp)
            ok,bgr=cap.retrieve()
            if not ok: break
            scale=min(1.,640/max(bgr.shape[:2]))
            small=cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            jpg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,85])[1]
            rgb=cv2.cvtColor(cv2.imdecode(jpg,1),cv2.COLOR_BGR2RGB)
            stream.update(net,rgb)
            for c in stream.faces:
                coverage.setdefault(c,round(stamp*.001,3))
            if len(coverage)==6 and 'six' not in coverage:
                coverage['six']=round(stamp*.001,3)
                print('all faces',coverage,flush=True)
            if stream.solution:
                return stream.solution['state'],dict(seconds=round(stamp*.001,3),frames=stream.frames,coverage=coverage,
                    inferred=len(stream.solution.get('inferred',[])))
    finally:
        cap.release()
    return None,dict(seconds=None,frames=stream.frames,known=54-stream.board().count('?'),coverage=coverage)


def main(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    paths=trials(args.live)
    reader=None if args.baseline else FaceReader(args.weights)
    stream_type=Stream if args.baseline else RecoveryStream if args.recover else NeuralStream
    rows=[]
    for i in args.groups:
        if i not in paths:
            files=sorted(args.live.glob(f'*-{i:02}-spin.trial.json'))
            if len(files)!=1:
                raise ValueError('Expected exactly one new trial for this group')
            trial=json.loads(files[0].read_text())
            if not (trial['blind'] and trial['result']=='correct' and trial['matches']==54 and trial['replay']):
                raise ValueError('No verified reference for this trial')
            paths[i]=args.live/trial['name']
        model=FaceReader([args.folds/f'dense{i}/face.pt']) if args.folds and i in TRAIN+VAL else reader
        state,row=infer(net,paths[i],model,args.rate,args.offset,stream_type)
        suffix='.review.json' if i in DIAG else '.scan.json'
        ref=json.loads(paths[i].with_suffix(suffix).read_text())['solution']['state']
        row['agrees_review' if i in DIAG else 'correct']=state==ref if state else None
        row.update(group=i,rate=args.rate,phase=args.offset)
        print(row,flush=True)
        rows.append(row)
        args.out.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('live',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--rate',type=float,default=14)
    parser.add_argument('--offset',type=float,default=0.)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--recover",action="store_true")
    mode.add_argument("--baseline",action="store_true",help="Replay calibrated HSV and multi-frame voting on identical frames")
    parser.add_argument('--folds',type=Path)
    parser.add_argument('--weights',type=Path,nargs='+',default=[WEIGHTS/'standard.pt',WEIGHTS/'strong.pt'])
    parser.add_argument('--groups',nargs='+',type=int,default=TRAIN+VAL+TEST+DIAG)
    args=parser.parse_args()
    if args.baseline and args.folds:
        parser.error('--baseline cannot use neural folds')
    main(args)
