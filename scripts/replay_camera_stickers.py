"""Paired online replay on the same cached detections. Score only after stopping."""
import argparse
import json
import os
from pathlib import Path
import numpy as np

from camera_stickers import CameraStickers
from real_sticker_data import trials, TRAIN, VAL, TEST, DIAG
from stream_cube import Stream, TARGET


class CachedStream(Stream):
    def warped(self, net, rgb):
        yield from net


def replay(cache, reader, stride):
    with np.load(cache,allow_pickle=False) as data:
        frames,conf,ratio,patch,sec = (data[k] for k in ('frame','conf','ratio','patch','sec'))
    stream = CachedStream(sticker_reader=reader)
    dummy = np.empty((96,96,3),dtype=np.uint8)
    for i in range(0,len(sec),stride):
        start,stop = np.searchsorted(frames,[i+1,i+2])
        crops = ((conf[j],ratio[j],TARGET,patch[j]) for j in range(start,stop))
        stream.update(crops,dummy)
        if stream.solution:
            return stream.solution['state'],round(float(sec[i]),3)
    return None,None


def main(args):
    os.umask(0o077)
    paths = trials(args.live)
    reader = CameraStickers(args.reader) if args.reader else None
    results = []
    for group in args.groups:
        state,seconds = replay(args.cache/f'{group:02}.npz',reader,args.stride)
        verified = group not in DIAG
        suffix = '.scan.json' if verified else '.review.json'
        record = json.loads(paths[group].with_suffix(suffix).read_text())
        match = state==record['solution']['state'] if state else None
        split = 'train' if group in TRAIN else 'val' if group in VAL else 'test' if group in TEST else 'unverified'
        result = dict(group=group,split=split,video_seconds=seconds,solved=bool(state),
                      **({'correct':match} if verified else {'agrees_with_review':match}))
        results.append(result)
        print(result,flush=True)
    args.out.write_text(json.dumps(dict(adapted=reader is not None,stride=args.stride,results=results),indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('live','cache','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--reader',type=Path)
    parser.add_argument('--groups',nargs='+',type=int,default=TRAIN+VAL+TEST+DIAG)
    parser.add_argument('--stride',type=int,default=1,choices=(1,2,3))
    main(parser.parse_args())
