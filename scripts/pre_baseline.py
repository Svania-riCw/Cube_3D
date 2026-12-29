"""Replay the frozen spatial reader at 14 fps. Never use camera consensus as the prediction."""
import json,sys,os
from pathlib import Path
import cv2,torch
from real_sticker_data import reference
from replay_spatial_camera import windows, ROOT, ort, SpatialReader, ADAPTIVE, decide, ORDER
from cube_model import apply_moves,SOLVED_STATE
from active_spatial_memory import ActiveMemory
from train_spatial_alignment import align_scan

LIVE=ROOT/'.cube-local/cv3/live'
def source(i):
    paths=list(LIVE.glob(f'*-{i:02}-spin.trial.json'))
    assert len(paths)==1
    return LIVE/json.loads(paths[0].read_text())['name']

@torch.inference_mode()
def evaluate(i,model,rows):
    state=first=None
    n=0
    for obs in rows:
        state,scores,support=model.scan(obs,state)
        n+=obs['rgb'].shape[1]
        if first is None:
            first=decide(scores[0].numpy(),support[0].numpy(),**ADAPTIVE)
    truth=''.join(ORDER[c] for c in reference(source(i)).flatten())
    raw=''.join(ORDER[c] if w>0 else '?' for c,w in zip(scores[0].argmax(-1),support[0]))
    return dict(group=i,views=n,raw_matches=sum(a==b for a,b in zip(raw,truth)),written=54-raw.count('?'),
                correct=(first[0]==truth and apply_moves(truth,first[1])==SOLVED_STATE) if first else None)

@torch.inference_mode()
def run(out,groups):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    reader=SpatialReader()
    torch.set_num_threads(2)
    for i in groups:
        old=ROOT/'.cube-local/cv3/adapter2/clips'/f'{i:02}.pt'
        dest=old if old.exists() else out/f'{i:02}.pt'
        if dest.exists():
            rows=torch.load(dest,map_location='cpu',weights_only=True)
        else:
            rows=[]
            for frames,evidence in windows(source(i),net,reader):
                obs,count=reader.encode(frames,evidence)
                if count:rows.append(obs)
            assert rows
            torch.save(rows,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        r=evaluate(i,reader.memory,rows)
        print(r,flush=True)
        (out/f'{i:02}.json').write_text(json.dumps(r))
if __name__=='__main__':
    os.umask(0o077)
    run(Path(sys.argv[1]),list(map(int,sys.argv[2:])))
