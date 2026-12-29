"""Re-evaluate cached Qwen quadrilaterals at exactly the replay timestamps."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from live_qwen import DirectStream


class Cached(DirectStream):
    def detect(self, row, rgb):
        q=row[1:].reshape(4,2)*np.float32([rgb.shape[1],rgb.shape[0]])
        if row[0]<.5 or not cv2.isContourConvex(q) or cv2.contourArea(q,oriented=True)<=0:
            return
        edges=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
        yield float(row[0]),float(edges.min()/max(edges.max(),.001)),q


def images(path):
    cap=cv2.VideoCapture(str(path))
    ms=0
    try:
        while cap.grab():
            t=cap.get(cv2.CAP_PROP_POS_MSEC)
            if t<ms:continue
            ms=max(ms+1000/12,t)
            frame=cv2.resize(cap.retrieve()[1],(640,360),interpolation=cv2.INTER_AREA)
            x=cv2.imdecode(cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])[1],1)
            yield cv2.cvtColor(x,cv2.COLOR_BGR2RGB),t
    finally:
        cap.release()


def replay(folder):
    cv2.setNumThreads(1)
    rows={}
    for path in sorted(folder.glob('*.webm')):
        k=path.stem[-7:]
        modes=['direct','visual']
        streams={m:Cached(m) for m in modes}
        pred={m:np.load(folder/'check'/(k+'.'+m+'.npy')) for m in modes}
        ref=json.loads((folder/'check'/(k[:2]+'-verified.json')).read_text())['state']
        row={}
        for i,(x,t) in enumerate(images(path)):
            for m in modes:
                if m in row:continue
                sol=streams[m].update(pred[m][i],x)['solution']
                if sol:
                    row[m]=dict(outcome='match' if sol['state']==ref else 'different',
                                seconds=round(t/1000,2),inferred=len(sol['inferred']))
            if len(row)==len(modes):break
        for m in modes:row.setdefault(m,dict(outcome='rescan'))
        print(k,row,flush=True)
        rows[k]=row
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(replay(args.folder),indent=2))
