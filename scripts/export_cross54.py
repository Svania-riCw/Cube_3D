"""Export a no-dependency, offline Qwen-observation demonstrator for the talk."""
from pathlib import Path
import json,torch
from replay_cross54 import restore
from score_cross54_real import reference
root=Path('.cube-local/cross54')
net=restore(Path('models/cube_vlm/spatial54/cross54/faces.pt'))
scores=torch.load(root/'stream.pt',map_location='cpu',weights_only=True)
with torch.inference_mode():
    _,_,_,aff=net(torch.rand(1,6,9,6))
    data=dict(roll=net.roll.tolist(),gain=net.gain.tolist(),ei=net.pairs.tolist(),ci=net.triplets.tolist(),
              edge=net.edge.sigmoid().tolist(),corner=net.corner.sigmoid().tolist(),aff=aff.tolist(),rows={})
    expected={}
    for i,groups in scores.items():
        row=dict(truth=reference(i).tolist())
        for kind,entries in groups.items():
            for stage,x in entries.items():
                if not x:continue
                key=kind+'_'+stage
                row[key]=dict(p=x['local'].tolist(),sec=x['sec'])
                expected[str(i)+'_'+key]=dict(pred=x['pred'].tolist(),u=x['pose'].tolist(),w=x['weights'].tolist())
        data['rows'][i]=row
    (root/'demo.json').write_text(json.dumps(data,separators=(',',':')))
    (root/'expect.json').write_text(json.dumps(expected,separators=(',',':')))
print('exported',len(expected))
