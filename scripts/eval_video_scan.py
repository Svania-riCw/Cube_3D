"""Judge exclusively on the original hidden scramble, after the scanner has returned."""
import argparse
from pathlib import Path
import json
import zlib
import numpy as np

from cube_model import SOLVED_STATE, apply_moves
from temporal_reconstruction import ORDER, reconstruct


def evaluate(folder,data,start,end):
    truth=np.load(data/'test-labels.npy',mmap_mode='r')
    textures=np.load(data/'test.npy',mmap_mode='r')
    rows=[]
    extended=[]
    extra_frames=0
    total_frames=0
    for i in range(start,end):
        with np.load(folder/f'{i:04d}.npz') as observation:
            if 'atlas_crc' in observation and int(observation['atlas_crc'])!=zlib.crc32(textures[i]):
                raise ValueError(f'Clip {i} belongs to a different texture set')
            if bool(observation.get('extended',False)):
                extended.append(i)
                extra_frames+=int(observation['frame_count'])-int(observation['initial_frames'])
            result=reconstruct(observation) if 'scores' in observation else dict(ok=False,reason='no_views')
            total_frames+=int(observation['frame_count']) if 'frame_count' in observation else 43
        original=''.join(ORDER[j] for j in truth[i].flatten())
        hit=result['ok'] and apply_moves(original,result['moves'])==SOLVED_STATE
        rows.append(dict(index=i,result=result,verified=bool(hit)))
        if not hit:
            print(i,'WRONG' if result['ok'] else result['reason'],result.get('gap'),result.get('penalty'),result.get('weak'))
    correct=sum(r['verified'] for r in rows)
    rejected=sum(not r['result']['ok'] for r in rows)
    counts=dict(start=start,end=end,cubes=len(rows),verified_on_truth=correct,needs_rescan=rejected,
                wrong_solution=len(rows)-correct-rejected,frames=total_frames)
    counts.update(extended_indices=extended,additional_frames=extra_frames)
    print(counts)
    (folder/'trials.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (folder/'metrics.json').write_text(json.dumps(counts,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=128)
    evaluate(**vars(p.parse_args()))
