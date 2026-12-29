"""Compare two spatial heads on identical Qwen observations, without camera fallback."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from active_spatial_memory import ActiveMemory, ADAPTIVE
from eval_spatial_memory import decide, ORDER
from live_spatial import SpatialStream
from real_sticker_data import TEST, trials
from spatial_cpu import SpatialReader
from stream_cube import TARGET
from track_cube_video import ROOT, ort


def windows(path, net, reader):
    stream = SpatialStream(reader)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError('Cannot decode video')
    due = 0
    try:
        while cap.grab():
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if stamp < due:
                continue
            due = max(due+1000/14,stamp)
            ok,bgr = cap.retrieve()
            if not ok:
                break
            scale = min(1.,640/max(bgr.shape[:2]))
            small = cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            jpg = cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,85])[1]
            rgb = cv2.cvtColor(cv2.imdecode(jpg,1),cv2.COLOR_BGR2RGB)
            # Continue collecting windows independently of the camera stopping rule.
            stream.camera.solution = None
            boxes = stream.camera.update(net,rgb)['boxes']
            frame = stream.crop(rgb,boxes)
            if frame is None:
                continue
            info = None
            if boxes:
                best = boxes[0]
                quad = np.float32(best['points'])*np.float32([rgb.shape[1],rgb.shape[0]])
                patch = cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(quad,TARGET),(96,96))
                info = best['face'],best['score'],patch
            stream.frames.append((frame,info))
            if len(stream.frames)==24:
                yield tuple(zip(*stream.frames))
                stream.frames.clear()
        if len(stream.frames)>=3:
            yield tuple(zip(*stream.frames))
    finally:
        cap.release()


@torch.inference_mode()
def compare(path,net,reader,models):
    states, proposals, raw = {}, {}, {}
    views = 0
    for frames,evidence in windows(path,net,reader):
        obs,count = reader.encode(frames,evidence)
        if obs is None:
            continue
        views += count
        for name,model in models.items():
            states[name],scores,support = model.scan(obs,states.get(name))
            logits,weight = scores[0].numpy(),support[0].numpy()
            prediction = decide(logits,weight,**ADAPTIVE)
            if prediction:
                proposals.setdefault(name,prediction[0])
            raw[name] = ''.join(ORDER[i] if w>0 else '?' for i,w in zip(logits.argmax(-1),weight))
    truth = json.loads(path.with_suffix('.scan.json').read_text())['solution']['state']
    return dict(views=views,heads={name:dict(proposed=name in proposals,correct=proposals.get(name)==truth,
                 final_written=54-board.count('?'),final_matches=sum(x==y for x,y in zip(board,truth)))
                 for name,board in raw.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('live',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    cv2.setNumThreads(1)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    net = ort.InferenceSession(str(ROOT/'journey/data/pose.onnx'),opt,providers=['CPUExecutionProvider'])
    reader = SpatialReader()
    torch.set_num_threads(1)
    models = dict(original=reader.memory,adapted=ActiveMemory(args.candidate,ROOT/'models/cube_vlm/spatial54/align.pt','cpu'))
    print('loaded',flush=True)
    paths = trials(args.live)
    rows = {}
    for i in TEST:
        rows[i] = compare(paths[i],net,reader,models)
        print(i,rows[i],flush=True)
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
