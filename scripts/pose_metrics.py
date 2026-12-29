"""Compare four corners in a common 320-pixel square image."""
import numpy as np


def metrics(gt, pred, ms):
    y=np.asarray(gt);p=np.asarray(pred)
    positive=y[:,0]>.5
    found=p[:,0]>=.5
    both=positive&found
    err=np.linalg.norm((p[:,1:]-y[:,1:]).reshape(-1,4,2)*320,axis=2)
    return dict(images=len(y),positives=int(positive.sum()),negatives=int((~positive).sum()),
                true_detections=int(both.sum()),false_detections=int((found&~positive).sum()),
                mean_px=float(err[both].mean()) if both.any() else None,
                all_under_10px=int((both&(err.max(1)<10)).sum()),
                p50_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))


def label(path):
    y=path.read_text().split()
    return [1]+np.array(y[5:],dtype='f').reshape(4,3)[:,:2].flatten().tolist() if y else [0]*9


if __name__=='__main__':
    from track_cube_video import ROOT,ort,cv2
    import time,json
    cv2.setNumThreads(1)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    net=ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    data=ROOT/'datasets/cube_pose'
    gt,pred,ms=[],[],[]
    for path in sorted((data/'images/val').glob('*.jpg')):
        gt.append(label(data/'labels/val'/(path.stem+'.txt')))
        x=cv2.resize(cv2.imread(str(path)),(320,320),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
        t=time.perf_counter()
        z=net.run(None,{'rgb':x.transpose(2,0,1)[None].astype('f')/255})[0][0]
        v=z[:,z[4].argmax()]
        pred.append([float(v[4])]+(v[5:].reshape(4,3)[:,:2]/320).flatten().tolist())
        ms.append(1000*(time.perf_counter()-t))
    result=metrics(gt,pred,ms[5:])
    print(result)
    (ROOT/'reports/cube_vlm/live/yolo.json').write_text(json.dumps(result,indent=2))
