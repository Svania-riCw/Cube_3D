"""Chronological replay using frozen Qwen features. Local face registration only.
Compare two existing fusion rules with same frozen learned global memory.
Use scan/trial metadata only after writing all predicted states to disk.
"""
import json,time,torch
from pathlib import Path
import numpy as np
from eval_token_memory import heads,load,OUT,select_views,SpatialVotes
from spatial_tokens import TEST,WEIGHTS
from cross54_faces import FaceQueries,root
from score_cross54_real import reference,report

def restore(path):
    state=load(path)
    net=FaceQueries(state['rounds'],state['triples'])
    net.load_state_dict(state['weights'])
    return net.eval()

@torch.inference_mode()
def replay(i,models,net):
    parts=[load(OUT/f'{k}{i}.pt') for k in ('real','alt')]
    data={k:torch.cat([p[k] for p in parts]) for k in ('tokens','frame','ratio','conf','sec')}
    groups={}
    views=list(select_views(models,data))
    for kind in ['learned','mean']:
        mem=SpatialVotes(models,kind,solve=False)
        states=[]
        for j,encoded in views:
            mem.push(encoded,float(data['conf'][j]),float(data['ratio'][j]))
            if min(mem.counts) and (not states or not np.array_equal(mem.board,states[-1][1])):
                states.append((round(float(data['sec'][j]),3),mem.board.copy()))
        if not states:
            groups[kind]=None
            continue
        x=torch.from_numpy(np.stack([s[1] for s in states]))
        rows=[net(batch) for batch in x.split(128)]
        p,u,att=[torch.cat([y[k] for y in rows]) for k in range(3)]
        confidence,pred=p.max(-1)
        ok=confidence.amin(-1)>=.60
        match=(pred[1:]==pred[:-1]).all(-1)&ok[1:]&ok[:-1]
        selected=torch.where(match)[0]
        first=int(selected[0])+1 if len(selected) else None
        def point(j):
            return dict(sec=states[j][0],local=x[j].clone(),prob=p[j].clone(),
                        pose=u[j].softmax(-1).clone(),weights=att[j].clone(),pred=pred[j].clone())
        groups[kind]=dict(first=None if first is None else point(first),last=point(-1))
    return groups

if __name__=='__main__':
    torch.set_num_threads(2)
    d=json.loads((root/'face_results.json').read_text())
    net=restore(root/'faces'/f"{d['chosen']}.pt")
    models,_=heads(WEIGHTS/'spatial54/token_memory')
    results={}
    start=time.monotonic()
    for g in TEST:
        results[g]=replay(g,models,net)
        print('predicted',g,round(time.monotonic()-start,2),flush=True)
    torch.save(results,root/'stream.pt')
    stats=[]
    for g,row in results.items():
        target=reference(g)
        for kind,entries in row.items():
            for when in ('first','last'):
                entry=entries[when] if entries else None
                n=int((entry['pred']==target).sum()) if entry else None
                stats.append(dict(group=g,kind=kind,when=when,sec=entry['sec'] if entry else None,correct=n))
    (root/'stream.json').write_text(json.dumps(stats,indent=2))
    for kind in ('learned','mean'):
        for when in ('first','last'):
            a=[r for r in stats if r['kind']==kind and r['when']==when]
            print(kind,when,[s['correct'] for s in a], [s['sec'] for s in a])
    print('DONE')
