"""Compare video-only predictions to independent references after inference."""
from pathlib import Path
import json
def main():
    out=Path('.cube-local/cross54/raw')
    records=[]
    for i in (15,17,18,19,20,21,22,23,24,25):
        path,=out.glob(f'*-{i:02}-spin.json')
        pred=json.loads(path.read_text())
        ref=Path('.cube-local/cv3/live')/(path.stem+'.scan.json')
        state=json.loads(ref.read_text())['solution']['state']
        row={k:pred[k] for k in ['frames','compute_sec']}
        row.update(group=i)
        for when in ['first','last']:
            r=pred[when]
            row[when]=None if r is None else dict(correct=sum(a==b for a,b in zip(r['state'],state)),sec=r['sec'])
        records.append(row)
        print(row)
    Path('reports/cube_vlm/spatial54/cross54/raw.json').write_text(json.dumps(records,indent=2))
    for key in ('first','last'):
        print(key,sum(r[key] is not None and r[key]['correct']==54 for r in records))
    print('total',sum(r['compute_sec'] for r in records),sum(r['frames'] for r in records))
if __name__=='__main__':main()
