"""Score direct 54-way outputs against previously verified physical reference."""
import json,torch
from pathlib import Path
import sys
root=Path('.cube-local/cross54')
def reference(i):
    folder=Path('.cube-local/cv3/live')
    file,=folder.glob(f'*-{i:02}-spin.scan.json')
    sol=json.loads(file.read_text())['solution']
    return torch.tensor(['URFDLB'.index(c) for c in sol['state']])
def report(pred,tag):
    rows={}
    for i,v in pred.items():
        if i==14:continue
        truth=reference(i)
        hit=int((v==truth).sum())
        rows[i]=hit
    print(tag,rows,'stickers',sum(rows.values()),'exact',sum(n==54 for n in rows.values()))
    (root/(tag+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    inputs=torch.load(root/'real_inputs.pt',weights_only=True,map_location='cpu')
    report({i:d['raw'].argmax(-1) for i,d in inputs.items()},'real_zero')
