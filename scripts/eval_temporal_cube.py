"""Evaluate motion on independent OpenCV rasterization. Never supply pose labels to inference."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import torch
from simulate_free_spin import render
from temporal_cube import VideoPose, tables, smooth_path


def clips(folder,split,start,end):
    data=np.load(folder/(split+'.npy'),mmap_mode='r')
    seed=47849 if split=='test' else 761987
    for index in range(start,end):
        labels=[]
        frames=render(data[index],np.random.default_rng(seed+index),labels)
        yield np.stack([cv2.resize(f,(96,96),interpolation=cv2.INTER_AREA) for f in frames]),labels


def score(pred,moves,reference):
    adjacent=(pred[:,1:]==reference[:,1:])&(pred[:,:-1]==reference[:,:-1])
    expected=(tables()[1][reference[:,:-1]]==reference[:,1:,None]).argmax(-1)
    return dict(pose=float((pred==reference).mean()),action=float((moves==expected).mean()),
                paired=float((adjacent&(moves==expected)).mean()),full_path=float((pred==reference).all(1).mean()))


@torch.inference_mode()
def evaluate(folder,model,out,split='test',start=0,end=128):
    cv2.setNumThreads(1)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    net=VideoPose()
    net.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
    net.to(dev).eval()
    trans=torch.as_tensor(tables()[1],device=dev)
    frames,labels=zip(*clips(folder,split,start,end))
    preds=[]
    for batch in torch.from_numpy(np.stack(frames)).split(8):
        inputs=batch.permute(0,1,4,2,3).to(dev)
        p,a,c=net(inputs)
        path,moves=smooth_path(p,a,trans)
        preds.append([x.cpu().numpy() for x in (p,a,c,path,moves)])
    p,a,c,path,moves=[np.concatenate(x) for x in zip(*preds)]
    out.mkdir(exist_ok=True,parents=True)
    # Cache model outputs only. The renderer labels are used below solely for scoring.
    for i in range(len(path)):
        np.savez(out/('%04d.npz'%(i+start)),pose=p[i],action=a[i],center=c[i],path=path[i],moves=moves[i])
    ref=np.asarray(labels)
    result=dict(split=split,start=start,end=end,clips=len(path),raw=score(p.argmax(2),a.argmax(2),ref),
                smoothed=score(path,moves,ref))
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--split',default='test')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=128)
    evaluate(**vars(p.parse_args()))
