"""Replay camera timestamps through the actual streaming detector. No reference input to Stream."""
from pathlib import Path
import argparse,json,time
import cv2
import numpy as np
from track_cube_video import ROOT,ort
from stream_cube import Stream

def replay(net,path,rate):
    cap=cv2.VideoCapture(str(path))
    stream=Stream()
    ms=0
    timing=[]
    log=[]
    prev=''
    while cap.grab():
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)
        if stamp<ms:continue
        ms=max(ms+1000/rate,stamp)
        ok,frame=cap.retrieve()
        if not ok:break
        small=cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA)
        jpg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,85])[1]
        start=time.perf_counter()
        image=cv2.cvtColor(cv2.imdecode(jpg,1),cv2.COLOR_BGR2RGB)
        s=stream.update(net,image)
        timing.append((time.perf_counter()-start)*1000)
        if s['board']!=prev:
            log.append([round(stamp/1000,2),s['board']])
            prev=s['board']
        if s['solution']:break
    cap.release()
    return dict(last=s,sec=round(stamp/1000,2),ms=np.percentile(timing,[50,95]).round(2).tolist(),
                throughput=round(1000/np.mean(timing),2),changes=log)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--rate',type=int,default=12)
    p.add_argument('--pattern',default='*.webm')
    args=p.parse_args()
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    results={}
    for path in sorted(args.folder.glob(args.pattern)):
        k=path.stem[-7:]
        r=replay(net,path,args.rate)
        sol=r['last']['solution']
        ref=args.folder/'check'/(k[:2]+'-verified.json')
        if ref.exists():
            r['match']=bool(sol and sol['state']==json.loads(ref.read_text())['state'])
        results[path.stem]=r
        args.out.write_text(json.dumps(results,ensure_ascii=False,indent=2))
        print(k,r.get('match'),r['sec'],r['ms'],r['throughput'],r['last']['counts'],r['last']['board'],flush=True)
