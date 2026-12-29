"""Export aggregate scores and face coverage, without recordings, states or session information."""
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
d = ROOT / '.cube-local/cv3/spatial_pre'
out = ROOT / 'reports/cube_vlm/spatial54/token_memory'
groups = [15,17,18,19,20,21,22,23,24,25]


def read(path):
    return json.loads(path.read_text())


def summarize(rows):
    yes = [r for r in rows if r['correct']]
    ts = [r['seconds'] for r in yes]
    return dict(confirmed=len(yes), wrong=sum(r['correct'] is False for r in rows),
                unconfirmed=sum(r['correct'] is None for r in rows),
                direct=sum(r['edits']==0 for r in yes),
                mean_seconds=round(mean(ts),4), median_seconds=median(ts), max_seconds=max(ts),
                rows=rows)


def results(prefix,mode):
    rows = [r for file in d.glob(prefix+'?.json') for r in read(file)['rows']
            if r['group'] in groups and r['mode']==mode]
    rows.sort(key=lambda r:r['group'])
    assert [r['group'] for r in rows]==groups
    return summarize(rows)


def export():
    out.mkdir(parents=True,exist_ok=True)
    baseline=[read(d/'clips'/f'{i:02}.json') for i in groups]
    meta=[read(d/f'head{i}.json') for i in range(8)]
    for r in meta:
        device=r.pop('device')
        r['peak_allocated_mib']=device['peak_allocated_mib']
    report=dict(train=meta[0]['train'],validation=meta[0]['val'],evaluation=groups,
                selection=read(d/'val.json')['ranks'],models=meta,
                baseline=baseline,single=results('test','learned'),
                augmented=results('recheck','learned'),weighted=results('recheck','mean'),
                stride4=results('sparse','learned'))
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    for k in ('single','augmented','weighted','stride4'):
        print(k,{f:v for f,v in report[k].items() if f!='rows'})
    for r in report['augmented']['rows']:
        print(r['group'],r['seconds'],r['edits'],r['history'][-1][0])


if __name__=='__main__':
    export()
