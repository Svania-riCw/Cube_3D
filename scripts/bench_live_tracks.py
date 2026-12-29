"""Compare readers with identical detected crops. Cache is local and includes no face labels."""
from pathlib import Path
import argparse,json,time
import numpy as np
import cv2
from track_cube_video import ort,ROOT,candidates
import fuse_cube_video as f
from scipy.special import softmax


def run(folder):
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    times=[]
    for path in sorted(folder.parent.glob('*.webm')):
        cap=cv2.VideoCapture(str(path))
        for i in range(150):
            if not cap.grab():break
            if i%10:continue
            frame=cv2.resize(cap.retrieve()[1],(640,360))
            crop=cv2.cvtColor(frame[:,140:500],cv2.COLOR_BGR2RGB)
            start=time.perf_counter()
            list(candidates(net,crop))
            times.append((time.perf_counter()-start)*1000)
        cap.release()
    result={'single_window_cpu_ms':np.percentile(times[5:],[50,95]).tolist(),'clips':{}}
    print(result,flush=True)
    for p in sorted(folder.glob('??-????.npz')):
        d=dict(np.load(p))
        d['logits']=np.load(p.with_suffix('.npy'))
        d['patch']=d['patch'][:,::2,::2].copy()
        ref=json.loads((folder/(p.stem[:2]+'-verified.json')).read_text())['state']
        row={'frames':int(d['frames']),'detected_frames':len(np.unique(d['t']))}
        for name,weight in [('HSV',0),('fusion',.12),('VLM',1)]:
            mask=np.ones(len(d['t']),bool)
            r=f.infer(d,mask,weight,reader_only=name=='VLM')
            row[name]='match' if r.get('state')==ref else 'different' if r['ok'] else r['reason']
        result['clips'][p.stem]=row
        print(p.stem,row,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(run(args.folder),indent=2))
