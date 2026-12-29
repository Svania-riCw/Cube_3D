"""Copy completed spatial checkpoints and publish validation/test status atomically."""
import argparse
import json
import time
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
REPORT=PROJECT/'reports/cube_vlm'
WEIGHTS=PROJECT/'models/cube_vlm'
ZONE=timezone(timedelta(hours=8))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError,ValueError):
        return None


def publish(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def copy_adapter(folder,out):
    # The training process writes the metric last. Skip a checkpoint still being saved.
    metric=read(folder/'metrics.json')
    if not metric or metric==read(out/'metrics.json'):
        return
    files=['adapter_config.json','adapter_model.safetensors','heads.pt']
    if any((folder/f).stat().st_mtime>(folder/'metrics.json').stat().st_mtime for f in files):
        return
    out.mkdir(exist_ok=True,parents=True)
    for f in files:
        tmp=out/(f+'.tmp')
        shutil.copyfile(folder/f,tmp)
        tmp.replace(out/f)
    publish(out/'metrics.json',metric)


def collect(root):
    REPORT.mkdir(exist_ok=True,parents=True)
    status=dict(updated=datetime.now(ZONE).isoformat(timespec='seconds'))
    for mode in ['motion','logic']:
        folder=root/('window-'+mode)
        latest=None
        if (folder/'validation.jsonl').exists():
            for line in (folder/'validation.jsonl').read_text().splitlines():
                try:
                    latest=json.loads(line)
                except ValueError:
                    continue
        copy_adapter(folder/'best',WEIGHTS/mode)
        status[mode]=dict(latest=latest,best=read(folder/'best/metrics.json'),
                          held_out=read(folder/'test.json'),exit_code=read(root/('window-'+mode+'.code')))
    for key in ['integration','confirmation']:
        folder=root/key
        result=read(folder/'metrics.json')
        status[key]=dict(complete=result is not None,exit_code=read(root/(key+'.code')),
                         counts=result or read(folder/'partial.json'),
                         snapshots={k:read(folder/('window-'+k)/'best/metrics.json') for k in ['motion','logic']})
        if result:
            publish(REPORT/(key+'.json'),status[key])
    publish(REPORT/'status.json',status)
    print(status['updated'],[(name,(status[name]['latest'] or {}).get('step')) for name in ('motion','logic')],flush=True)
    return all(status[key]['exit_code'] is not None for key in ('motion','logic','integration','confirmation'))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--until',type=int,default=0,help='Monitor until this Unix time')
    args=p.parse_args()
    while True:
        try:
            if collect(args.root):
                break
        except OSError as exc:
            print('Filesystem temporarily unavailable:',exc,flush=True)
        if time.time()>=args.until:
            break
        time.sleep(60)
