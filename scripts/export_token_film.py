"""Replay the verified camera example. Export only model readouts for the film."""
import argparse
import json
import os
from pathlib import Path
import torch
from eval_token_memory import OUT, SpatialVotes, heads, load, select_views, ORDER, apply_moves, SOLVED_STATE

@torch.inference_mode()
def export(dest):
    torch.set_num_threads(1)
    i=17
    models,_=heads()
    bank=SpatialVotes(models)
    base,extra=[load(OUT/f'{name}{i}.pt') for name in ('real','alt')]
    data={k:torch.cat([base[k],extra[k]]) for k in ('tokens','frame','conf','ratio','sec')}
    trace=[dict(sec=0,board='?'*54,face=-1,done=False)]
    for j,x in select_views(models,data):
        bank.push(x,float(data['conf'][j]),float(data['ratio'][j]))
        center=torch.stack([l.softmax(-1)[4,:6] for h,l,k in x]).mean(0)
        face=int(center.argmax()) if float(center.max())>.5 else -1
        board=''.join(ORDER[int(p.argmax())] if p.max()>=.5 else '?' for p in bank.board.reshape(-1,6))
        trace.append(dict(sec=float(data['sec'][j]),board=bank.solution['state'] if bank.solution else board,
                          face=face,done=bool(bank.solution)))
        if bank.solution:break
    from pre_baseline import source
    from real_sticker_data import reference
    expected=''.join(ORDER[k] for k in reference(source(i)).flat)
    assert bank.solution and bank.solution['state']==expected and bank.solution['edits']==0
    assert apply_moves(expected,bank.solution['moves'])==SOLVED_STATE
    print(len(trace)-1,trace[-1]['sec'],len(bank.solution['moves']),flush=True)
    dest.write_text(json.dumps(dict(events=trace,moves=len(bank.solution['moves']))))

if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    export(p.parse_args().dest)
