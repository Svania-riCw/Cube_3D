"""Combine repeated, unordered face detections from a moving handheld cube.

Estimate sticker hues separately for each recording and each validation split.
Reject conflicting handedness and retain source-frame indices for review.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax

from vlm_cube_decode import ORDER,free_spin


def load_tracks(paths):
    parts=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as batch:
            if len(batch['t']):
                parts.append({name:batch[name] for name in batch.files})
    if not parts:
        raise ValueError('No faces detected')
    return {name:np.concatenate([a[name] for a in parts]) for name in parts[0]}


def calibrated_cells(patch):
    """Estimate hue peaks per clip, using all stickers without face labels."""
    import cv2
    hsv = cv2.cvtColor(patch.reshape(-1,96,3), cv2.COLOR_RGB2HSV)
    cells = hsv.reshape(-1,3,32,3,32,3).transpose(0,1,3,2,4,5).reshape(-1,9,32,32,3)
    hue, sat, val = np.moveaxis(cells[:,:,6:26,6:26].astype('f'), -1, 0)
    visible = (sat > 58) & (val > 48)
    # Red and orange straddle the HSV wrap. Use priors for absent colours in live frames.
    hist = np.bincount(hue[visible].astype(int), minlength=180)
    hist = sum(np.roll(hist,i) for i in range(-2,3))
    peaks = []
    for lo,hi,default in [(161,180,174),(55,93,78),(24,45,32),(2,19,7),(96,133,111)]:
        k = lo + int(hist[lo:hi].argmax())
        peaks.append(k if hist[k] > .012*hist.sum() else default)
    delta = abs(hue[...,None]-np.float32(peaks))
    delta = np.minimum(delta,180-delta)
    dist = delta / np.float32([4,10,6,4,11])
    weights = np.exp(-.5*dist**2)
    weights /= np.maximum(weights.sum(-1,keepdims=True),.18)
    colored = (weights*visible[...,None]).mean((2,3))
    white = ((sat < 52) & (val > 94)).mean((2,3))
    obs = np.concatenate([white[...,None],colored],axis=-1).astype('f')
    # Preserve white centres with a blue maker’s mark.
    obs[:,4,0] += .55*((obs[:,4,0]>.20)&(obs[:,4,5]>.10))
    return obs


def consensus(a,quality,confidence,frames):
    # Compare every orientation against candidate medoids. A bad view must
    # agree on several visible stickers before it can influence the vote.
    a=a/(a.sum(2,keepdims=True)+.005)
    def rotations(cells):
        return np.stack([np.rot90(cells.reshape(-1,3,3,*cells.shape[2:]),i,(1,2)).reshape(cells.shape)
                         for i in range(4)],axis=1)
    v,w=rotations(a),rotations(confidence)
    best=-1
    for idx in np.argsort(-quality)[:22]:
        ref=a[idx]
        for _ in range(4):
            match=(((v*ref).sum(-1)-.48)*w).sum(2)
            choices=match.argmax(1)
            weight=quality*np.clip((match.max(1)-.8)/3,0,1)**2
            keep=np.arange(len(weight)),choices
            board=(w[keep][:,:,None]*weight[:,None,None]*v[keep]).sum(0)
            # Keep the prior proportional to evidence, so halving the
            # frame rate does not swamp a short glimpse with a fixed prior.
            prior=.014*max(float(weight.sum()),1e-6)
            ref=(board+prior)/(board.sum(1,keepdims=True)+6*prior)
        # A single sharp but misaligned crop can outscore repeated glimpses.
        # Require corroboration from another frame at mode selection time.
        if len(np.unique(frames[weight>.01]))<2:
            continue
        if weight.sum()>best:
            winner=ref,weight,choices
            best=weight.sum()
    return winner if best>0 else None


def infer(data,mask,vlm_weight=.12,*,reader_only=False):
    t,patch,score,ratio,logits=(data[k][mask] for k in ('t','patch','score','ratio','logits'))
    if not len(t):
        return dict(ok=False,reason='no_views')
    raw=softmax(logits.astype("f")/1.7,axis=-1) if reader_only else calibrated_cells(patch)
    purity=raw.max(2)
    # The independent VLM colour posterior is least reliable on the logo.
    vlm=softmax(logits.astype('f')/1.7,axis=-1)
    obs=raw.copy() if reader_only else (1-vlm_weight)*raw+vlm_weight*vlm*purity[:,:,None]
    obs[:,4]=raw[:,4]
    dark=np.clip((90.-patch.max(3))/50,0,1)
    sep=sum(dark[:,lo:lo+8,:].mean((1,2))+dark[:,:,lo:lo+8].mean((1,2)) for lo in (28,60))/4
    rank=score*ratio**.5*purity.mean(1)**2*(.3+sep)
    scores=[]
    sources={}
    missing=[]
    for f,label in enumerate(ORDER):
        ids=np.flatnonzero((purity[:,4]>.29)&(obs[:,4].argmax(1)==f)&(rank>.045))
        if not len(ids):
            missing.append(label)
            continue
        mode=consensus(obs[ids],rank[ids],np.clip((purity[ids]-.18)/.48,0,1),t[ids])
        if mode is None:
            missing.append(label)
            continue
        ref,weight,rot=mode
        votes=[i for i in np.argsort(-weight) if weight[i]>.01]
        if len(np.unique(t[ids[votes]]))<2:
            missing.append(label)
            continue
        sources[label]=[dict(frame=int(t[ids[i]]),ccw=int(rot[i])) for i in votes[:8]]
        ref[4]=np.eye(6)[f]
        scores.append(ref)
    if missing:
        return dict(ok=False,reason='missing',faces=missing)
    scores=np.array(scores)
    candidates=[]
    for mirror in (False,True):
        adjusted=scores.reshape(6,3,3,6)
        if mirror:
            adjusted=adjusted[:,:,::-1,:]
        adjusted=adjusted.reshape(6,9,6)
        result=free_spin(np.log(.02+adjusted))
        if result['ok']:
            result.update(mirror=mirror,raw=''.join(ORDER[c] for c in adjusted.argmax(2).flat))
            candidates.append(result)
    if len(candidates)!=1:
        return dict(ok=False,reason='ambiguous' if candidates else 'no_legal_alignment',sources=sources)
    return dict(**candidates[0],sources=sources)


def evaluate(data):
    t=data['t']
    result=infer(data,np.ones(len(t),bool))
    checks={}
    for label,mask in [('even',t%2==0),('odd',t%2==1)]:
        check=infer(data,mask)
        checks[label]=dict(ok=check['ok'],state=check.get('state'),reason=check.get('reason'),missing=check.get('faces'),
                           agrees=bool(result['ok'] and check.get('state')==result['state']))
    return dict(detections=len(t),detected_frames=len(np.unique(t)),result=result,
                split_consistent=all(check['agrees'] for check in checks.values()),
                split_checks=checks,verified_on_physical_cube=None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    report=evaluate(load_tracks(sorted(args.directory.glob('*.npz'))))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print({k:v for k,v in report['result'].items() if k!='sources'},report['split_checks'])
