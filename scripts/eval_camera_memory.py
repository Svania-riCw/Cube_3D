"""Evaluate frozen readouts with known addresses on the same held-out stimuli."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from real_sticker_data import TEST
from train_camera_memory import CubeMemory, data_for, evaluate, mix, pools, samples


@torch.inference_mode()
def benchmark(args):
    args.device = 'cpu'
    torch.set_num_threads(1)
    model = CubeMemory(structured=True).eval()
    target = torch.tensor(np.load(args.atlas/'test-labels.npy').reshape(-1,54)).long()
    real = pools(*data_for(args,TEST))
    synthetic = pools(torch.tensor(samples(np.load(args.atlas/'test.npy')).reshape(-1,25,3)),target.flatten())
    results = {}
    for name in ['original','reader_only','reader_and_memory']:
        if name=='original':
            model.load_state_dict(torch.load(args.weights,weights_only=True,map_location='cpu'))
        elif name=='reader_only':
            weights = model.state_dict()
            weights.update(torch.load(args.reader,weights_only=True,map_location='cpu'))
            model.load_state_dict(weights)
        else:
            model.load_state_dict(torch.load(args.out/'camera54.pt',weights_only=True,map_location='cpu'))
        torch.manual_seed(21503)
        checks = [(mix(model,target,source,v),target) for source,v in [(real,1),(real,3),(synthetic,3)]]
        results[name] = dict(zip(['camera_resampled_1','camera_resampled_3','synthetic_3'],evaluate(model,checks)))
    report = dict(splits=list(TEST),known_addresses=True,roll_rate=.055,results=results)
    print(json.dumps(report),flush=True)
    (args.out/'heldout.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for name in ('live','cache','atlas','reader','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--weights',type=Path,default=Path('models/cube_vlm/spatial54/structured.pt'))
    benchmark(parser.parse_args())
