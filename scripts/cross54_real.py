"""Replay existing recordings without invoking a state solver. No reference reads."""
import json,os
from pathlib import Path
import torch
from eval_token_memory import heads,load,OUT,select_views,SpatialVotes
from spatial_tokens import TEST,VAL
from train_spatial_memory import CubeMemory
from train_cross54 import Cross54
root=Path('.cube-local/cross54')

@torch.no_grad()
def direct(net,local,i):
    path=OUT.parent/'adapter2/clips'/f'{i:02}.pt'
    if not path.exists():path=OUT/'clips'/path.name
    batches=[]
    for obs in load(path):
        h,l,q,avg=local.observe(obs)
        norm=q.sum(2).clamp_min(1e-5)
        b={k:obs[k].float() for k in ('pose','motion','action','turns','code')}
        b.update(prob=(l.softmax(-1)*q).sum(2)/norm,h=(h*q).sum(2)/norm,q=norm.squeeze(-1),avg=avg)
        b['pred_pose']=net.predict_pose(b)
        batches.append(b)
    if not batches:return None
    allviews={k:torch.cat([b[k] for b in batches],1) for k in batches[0]}
    scores,_,_=net.attend(allviews,allviews['pred_pose'])
    return scores[0].cpu()

@torch.no_grad()
def groups(i,models):
    # Fixed end of video. No solver, label-based filtering or early stopping.
    parts=[load(OUT/f'{k}{i}.pt') for k in ('real','alt')]
    data={k:torch.cat([p[k] for p in parts]) for k in ('tokens','frame','ratio','conf','sec')}
    memory=SpatialVotes(models,solve=False)
    for j,encoded in select_views(models,data):
        memory.push(encoded,float(data['conf'][j]),float(data['ratio'][j]))
    assert memory.solution is None and memory.candidate is None
    return torch.tensor(memory.board),memory.counts

if __name__=='__main__':
    torch.set_num_threads(2)
    name=json.loads((root/'direct.json').read_text())['chosen']
    w=load(root/name[:2]/(name[-1]+'.pt'))
    net=Cross54(w['mode'],w['hops']).eval()
    net.load_state_dict(w['weights'])
    local=CubeMemory(True).eval()
    local.load_state_dict(load(Path('models/cube_vlm/spatial54/structured.pt')))
    models,_=heads()
    result={}
    for i in VAL+TEST:
        raw=direct(net,local,i)
        board,counts=groups(i,models)
        result[i]=dict(raw=raw,board=board,counts=counts)
        print(i,counts,None if raw is None else raw.shape,flush=True)
    torch.save(result,root/'real_inputs.pt')
