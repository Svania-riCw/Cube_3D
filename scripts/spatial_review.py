"""Use independent spatial adapters as soft evidence, retaining exact cube checks."""
import json
import cv2
import numpy as np
import torch
from spatial_views import Logic, Motion, POSES
from train_spatial_vlm import SpatialReader, restore_heads


class SpatialReview:
    def __init__(self, base, root):
        def load(task):
            path = root/('window-'+task.title)/'best'
            print(task.title, json.loads((path/'metrics.json').read_text())['step'], flush=True)
            reader=SpatialReader(base,path,task).cuda().eval()
            restore_heads(reader,path)
            return reader
        self.motion=load(Motion('cuda'))
        self.logic_task=Logic('cuda')
        self.logic=load(self.logic_task)

    @torch.no_grad()
    def pose_score(self, stream, found):
        obs=[cv2.resize(stream[t],(128,128),interpolation=cv2.INTER_AREA) for t,_,_ in found]
        pairs=torch.from_numpy(np.stack([np.concatenate([a,b],axis=1)
                                         for a,b in zip([obs[0]]+obs[:-1],obs)]))
        results=[]
        for batch in pairs.split(12):
            prev,cur,action=self.motion(batch.cuda())
            # Joint probability of current pose, marginalizing previous pose and turn.
            joint=(prev.log_softmax(1)[:,:,None]+cur.log_softmax(1)[:,self.motion.transitions]
                   +action.log_softmax(1)[:,None,:]).flatten(1).softmax(1)
            # Integrate out the unknown camera-up direction for centre confidence.
            centers=torch.tensor([p[0] for p in POSES],device='cuda')[self.motion.transitions.flatten()]
            results.append((joint@torch.nn.functional.one_hot(centers,6).float()).cpu())
        return torch.cat(results)

    @torch.no_grad()
    def assess(self, subset, chosen, proposal):
        # The pose solver proposes rotations. This adapter sees the photographed
        # cubie patches, not the ground-truth colors or the solver's corrected labels.
        pieces=[]
        for j,f in enumerate('URFDLB'):
            idx=chosen[proposal['order'][j]]
            im=subset[idx].rot90(-proposal['rotations'][f],(0,1))
            pieces.append(im.view(96,2,96,2,3).float().mean((1,3)).byte())
        x=torch.stack(pieces).cuda().reshape(6,3,32,3,32,3)
        patches=x.permute(0,1,3,2,4,5).reshape(54,32,32,3)
        ordered=patches[self.logic_task.slots].reshape(8,6,32,32,3)
        im=ordered.permute(0,2,1,3,4).reshape(1,256,192,3)
        logits,_=self.logic(im)
        return logits[0].softmax(0)[1].item()
