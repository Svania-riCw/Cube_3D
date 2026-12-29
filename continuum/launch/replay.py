"""Rebuild the English film's empty-memory demo from cached Qwen observations."""
from eval_token_memory import heads,load,OUT,select_views,SpatialVotes,ORDER
from cube_model import validate_and_solve,apply_moves,SOLVED_STATE
import os,json,torch
from pathlib import Path
torch.set_num_threads(1)
models,_=heads()
inputs=[load(OUT/f'{k}17.pt') for k in ['real','alt']]
data={k:torch.cat([d[k] for d in inputs]) for k in ('tokens','frame','conf','ratio','sec')}
# The cube enters the crop after the recording starts. Only submit visible views.
bank=SpatialVotes(models)
events=[dict(sec=0,board='?'*54,face=-1,done=False)]
for j,encoded in select_views(models,data):
    ts=round(float(data['sec'][j]),3)
    if ts<.60:continue
    bank.push(encoded,float(data['conf'][j]),float(data['ratio'][j]))
    code=''.join(ORDER[int(p.argmax())] if p.max()>=.5 else '?' for f in bank.board for p in f)
    if bank.solution:code=bank.solution['state']
    events.append(dict(sec=ts,board=code,face=-1,done=bool(bank.solution)))
    if bank.solution:break
    if ts>9:break
print([(e['sec'],54-e['board'].count('?')) for i,e in enumerate(events) if not i or e['board'].count('?')!=events[i-1]['board'].count('?')])
assert bank.solution
steps=validate_and_solve(code)['moves']
reference=json.loads(Path('.cube-local/vlm-exhibit/dec30/physical/trace.json').read_text())['events'][-1]['board']
assert code==reference and apply_moves(code,steps)==SOLVED_STATE
print(events[-1]['sec'],len(steps),bank.solution['edits'])
Path(os.environ['MIRROR_WORK'],'sequence.json').write_text(json.dumps(dict(events=events,solution=steps,moves=len(steps))))
