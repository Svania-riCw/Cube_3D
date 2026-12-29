"""Export a recorded model run for the offline exhibition. Never feed truth to inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from cube_model import SOLVED_STATE,apply_moves
from simulate_free_spin import render,thumbnail
from temporal_reconstruction import FACE,ORDER,PERM,ROT,evidence,reconstruct


def export(data,scores,out,index,variable):
    textures=np.load(data/'test.npy',mmap_mode='r')[index]
    frames=list(render(textures,np.random.default_rng((82849 if variable else 47849)+index),variable=variable))
    with np.load(scores/f'{index:04d}.npz') as obs:
        path,colors,w=evidence(obs)
        result=reconstruct(obs)
        quads=obs['quads']
        visibility=obs['visibility']
        indices=obs['indices'] if 'indices' in obs else np.arange(len(frames))
    truth=np.load(data/'test-labels.npy')[index]
    state=''.join(ORDER[i] for i in truth.flatten())
    assert result['ok'] and apply_moves(state,result['moves'])==SOLVED_STATE
    history=[]
    accum=np.zeros((6,9,6))
    support=np.zeros((6,9))
    for k,p in enumerate(path):
        f=int(FACE[p])
        perm=PERM[p]
        weight=w[k,perm]
        accum[f]+=weight[:,None]*np.log(.003+colors[k,perm])
        support[f]+=weight
        # Do not display a confident sticker until the observations support it.
        best=np.sort(accum,axis=2)
        certain=(support>.22)&(best[:,:,5]-best[:,:,4]>.32)
        text=''.join(ORDER[j] if seen else '?' for j,seen in zip(accum.argmax(2).flat,certain.flat))
        history.append(dict(t=int(indices[k*2]),f=f,rot=int(ROT[p]),state=text,
                            quad=quads[k,1].round(1).tolist(),
                            hidden=np.flatnonzero(visibility[k,1]<.5).tolist()))
    record=dict(index=index,variable=variable,frames=[thumbnail(im) for im in frames],
                history=history,result=result)
    out.write_text(json.dumps(record,separators=(',',':')))
    print('frames',len(frames),'keyframes',len(history),'moves',len(result['moves']),'bytes',out.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('scores',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--variable',action='store_true')
    export(**vars(p.parse_args()))
