"""Isolate warm single-face read latency and pixel accuracy on identical synthetic crops."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cube_vlm import Reader
from fuse_cube_video import calibrated_cells

def bench(fn, values, batch):
    elapsed=[]
    for i in range(65):
        x=values[i:i+batch]
        torch.cuda.synchronize()
        t=time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        if i>=5:
            elapsed.append((time.perf_counter()-t)*1000)
    return dict(batch=batch,p50=float(np.median(elapsed)),p95=float(np.percentile(elapsed,95)),
                faces_s=1000*batch/float(np.mean(elapsed)))

@torch.inference_mode()
def main(args):
    start=time.perf_counter()
    model=Reader(args.base,args.adapter,size=192).cuda().eval()
    torch.cuda.synchronize()
    result={'load_seconds':time.perf_counter()-start,'gpu':torch.cuda.get_device_name()}
    x=np.load(args.data/'test.npy').reshape(-1,192,192,3)
    y=np.load(args.data/'test-labels.npy').reshape(-1,9)
    def vlm(batch):
        return model(torch.from_numpy(batch).cuda()).float().cpu().numpy()
    def hsv(batch):
        return np.stack([calibrated_cells(im[None,::2,::2])[0] for im in batch])
    for name,fn in [('vlm',vlm),('hsv',hsv)]:
        out=[bench(fn,x,b) for b in [1,8,24]]
        scores=np.concatenate([fn(x[i:i+24]) for i in range(0,len(x),24)])
        hit=scores.argmax(-1)==y
        result[name]=dict(timing=out,faces=len(x),cell=float(hit.mean()),face=float(hit.all(1).mean()))
        print(name,result[name],flush=True)
    args.out.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('base','adapter','data','out'):p.add_argument(key,type=Path)
    main(p.parse_args())
