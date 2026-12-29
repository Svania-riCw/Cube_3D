"""Evaluate different samplings of the same detections without providing truth to the model."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from dense_camera import RecoveryStream,NeuralStream,FaceReader
from real_sticker_data import TRAIN,VAL,TEST,DIAG,trials
from stream_cube import TARGET,ORDER


class Replay(RecoveryStream):
    def warped(self,net,rgb):
        for i in net:
            self.idx=i
            yield self.conf[i],self.ratio[i],TARGET,self.patches[i]

    def read_cells(self,patch):
        return self.probs[self.idx]


def predict(reader,data):
    crops=data['patch']
    return np.concatenate([reader.predict(crops[i:i+48]) for i in range(0,len(crops),48)])


def scan(batch,stride,offset):
    s=Replay(None)
    s.patches,s.conf,s.ratio,s.probs=[batch[k] for k in ['patch','conf','ratio','probs']]
    frame,sec=batch['frame'],batch['sec']
    dummy=np.empty((96,96,3),np.uint8)
    for i in range(offset,len(sec),stride):
        start,stop=np.searchsorted(frame,[i+1,i+2])
        s.update(range(start,stop),dummy)
        if s.solution:
            return s.solution['state'],dict(seconds=round(float(sec[i]),3),solved=True,frames=s.frames)
    return None,dict(seconds=None,solved=False,known=54-s.board().count('?'),
                     support=[s.faces.get(c,(None,0))[1] for c in ORDER],frames=s.frames)


def run(args):
    os.umask(0o077)
    torch.set_num_threads(1)
    paths=trials(args.live)
    groups=dict(cv=TRAIN+VAL,test=TEST,review=DIAG)[args.split]
    report=[]
    for i in groups:
        files=[args.root/f'dense{i}/face.pt'] if args.split=='cv' else [args.root/f/'face.pt' for f in args.models]
        reader=FaceReader(files)
        with np.load(args.cache/f'{i:02}.npz') as d:
            batch=dict(d)
        batch['probs']=predict(reader,batch)
        for stride in args.strides:
            for offset in range(stride):
                state,result=scan(batch,stride,offset)
                suffix='.review.json' if i in DIAG else '.scan.json'
                expected=json.loads(paths[i].with_suffix(suffix).read_text())['solution']['state']
                result['agrees_review' if i in DIAG else 'correct']=expected==state if state else None
                result.update(group=i,stride=stride,offset=offset)
                print(result,flush=True)
                report.append(result)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ['live','cache','root','output']:
        parser.add_argument(key,type=Path)
    parser.add_argument('--models',nargs='+',default=['dense14','strong'])
    parser.add_argument('--strides',nargs='+',type=int,default=[1,2])
    parser.add_argument('--split',choices=['cv','test','review'],required=True)
    run(parser.parse_args())
