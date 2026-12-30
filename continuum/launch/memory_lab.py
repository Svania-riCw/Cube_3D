"""Rebuild a standalone memory lab from the same features used by the film.
Run with the replay.py Python environment. No external requests or GPU needed.
"""
from pathlib import Path
import base64,json,os,sys
work=Path(os.getenv('MIRROR_WORK','.cube-local/vlm-exhibit/premiere'))
out=Path('.cube-local/vlm-exhibit/memory')
out.mkdir(parents=True,exist_ok=True)
cache=out/'data.json'
if '--render' not in sys.argv:
    from orientation_solver import solve_face_orientations,_EDGES,_CORNERS
    from cube_model import apply_moves,SOLVED_STATE
    from eval_token_memory import heads,load,OUT,select_views,SpatialVotes,ORDER
    import torch, numpy as np
    torch.set_num_threads(1)
    source=json.loads((work/'sequence.json').read_text())
    models,ranks=heads()
    print('heads',ranks)
    bank=SpatialVotes(models)
    inputs=[load(OUT/f'{k}17.pt') for k in ['real','alt']]
    data={k:torch.cat([d[k] for d in inputs]) for k in ('tokens','frame','conf','ratio','sec')}
    def snapshot(t):
        code=''.join(ORDER[p.argmax()] if p.max()>=.5 else '?' for face in bank.board for p in face)
        return dict(t=round(t*1000),code=code,p=bank.board.reshape(54,6).tolist(),n=bank.counts[:],views=[len(r) for r in bank.bank])
    events=[snapshot(0)]
    for j,encoded in select_views(models,data):
        t=round(float(data['sec'][j]),3)
        if t<.60:continue
        bank.push(encoded,float(data['conf'][j]),float(data['ratio'][j]))
        events.append(snapshot(t))
        if bank.solution:break
    solution=source['events'][-1]['board']
    assert bank.solution['state']==solution and not bank.solution['edits']
    assert apply_moves(solution,source['solution'])==SOLVED_STATE
    assert events[-1]['t']==5936 and len(events)==len(source['events'])
    assert all(evt['code']==orig['board'] for evt,orig in zip(events[:-1],source['events']))
    def cases(s):
        normal=solve_face_orientations(s,include_states=True)
        mirrored=solve_face_orientations(''.join(s[i:i+3][::-1] for i in range(0,54,3)),include_states=True)
        return [normal,mirrored]
    examples=[]
    for seq in ['', 'R','R U','R U F','R2','R2 L2','R2 F2','R2 F2 U2',"R U R' U'","U2 D2 R2","F2 B2 U2"]:
        a=apply_moves(SOLVED_STATE,seq.split())
        stats=cases(a)
        print(seq,[s['num_valid_candidates'] for s in stats])
        if any(s['num_valid_candidates']>1 for s in stats):
            examples.append((seq,a,stats))
    stats=cases(events[-1]['code'])
    print('raw',events[-1]['code'],events[-1]['n'],events[-1]['views'],stats, 'mirror',bank.solution['mirror'])
    print('before',events[-2]['code'],cases(events[-2]['code']))
    for e in events:
        print(e['t'],e['code'].count('?'),e['n'])
    assert examples
    seq,a,multi=examples[0]
    cache.write_text(json.dumps(dict(events=events,solution=solution,moves=source['solution'],stats=stats,multi=multi,example=a,sequence=seq,edges=_EDGES,corners=_CORNERS),separators=(',',':')))
if '--extract' not in sys.argv:
    info=json.loads(cache.read_text())
    for event in info['events']:
        frame=round(event['t']*24/1000)
        event['img']=base64.b64encode((work/'camera'/('%04d.jpg'%frame)).read_bytes()).decode()
    template=Path(__file__).with_name('memory_lab.html').read_text()
    result=template.replace('/*DATA*/null',json.dumps(info,separators=(',',':')))
    target=Path('demo/CUBE_Spatial_Memory.html')
    tmp=out/'build.html'
    tmp.write_text(result)
    tmp.replace(target)
    print(target,target.stat().st_size)
