"""After-the-fact comparison of stream outputs with a browser-verified scan."""
from pathlib import Path
import sys
import json
import torch
import numpy as np
import cv2
from dense_camera import FaceReader, WEIGHTS, ORDER
from real_sticker_data import extract,reference
from eval_dense_camera import Replay,predict

root=Path('.cube-local/cv3/adapter3')
folder=Path('.cube-local/cv3/live')
torch.set_num_threads(1)
cv2.setNumThreads(1)
reader=FaceReader([WEIGHTS/'standard.pt',WEIGHTS/'strong.pt'])
for i in map(int,sys.argv[1:]):
    trial,=folder.glob(f'*-{i:02}-spin.trial.json')
    path=folder/json.loads(trial.read_text())['name']
    extract((i,path),root,14)
    with np.load(root/f'{i:02}.npz') as data:
        b=dict(data)
    s=Replay(None)
    s.patches,s.conf,s.ratio=b['patch'],b['conf'],b['ratio']
    s.probs=predict(reader,b)
    snapshots=[]
    for j,t in enumerate(b['sec']):
        a,z=np.searchsorted(b['frame'],[j+1,j+2])
        s.update(range(a,z),np.empty((96,96,3)))
        if len(s.scores)==6 and (not snapshots or t-snapshots[-1][0]>3 or s.solution):
            snapshots.append((t,dict(s.scores),dict(s.faces)))
        if s.solution:break
    truth=reference(path)
    for t,scores,faces in snapshots:
        errors={}
        for f,c in enumerate(ORDER):
            p=scores[c]
            y=min([np.rot90(truth[f],k).ravel() for k in range(4)],key=lambda v:(v!=p.argmax(1)).sum())
            for j in range(9):
                if y[j]!=p[j].argmax() or faces[c][0][j]=='?':
                    errors[c+str(j)]=(ORDER[y[j]],ORDER[p[j].argmax()],round(float(p[j].max()),2),round(float(p[j,y[j]]),2))
        print(i,round(t,2),[faces[c][1] for c in ORDER],errors,flush=True)
