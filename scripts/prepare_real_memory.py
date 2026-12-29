"""Align training/validation crops to verified states offline. No held-out recordings here."""
import os
import torch
from dense_camera import FaceReader
from real_sticker_data import reference
from pre_baseline import source
from spatial_tokens import OUT,WEIGHTS,TRAIN,VAL
from temporal_reconstruction import PERM,FACE

@torch.no_grad()
def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    teacher=FaceReader([WEIGHTS/'spatial54/camera_v4'/f'face{i}.pt' for i in range(3)])
    for i in TRAIN+VAL:
        data=torch.load(OUT/f'real{i}.pt',weights_only=True)
        truth=torch.tensor(reference(source(i)).copy()).long().view(6,9)
        targets=truth[FACE].gather(1,torch.tensor(PERM))
        probs=torch.cat([torch.from_numpy(teacher.predict(p.numpy())) for p in data['patch'].split(48)])
        support=torch.einsum('nsc,psc->nps',probs,torch.nn.functional.one_hot(targets,6).float())
        total=support.sum(-1)
        scores,poses=total.topk(2,dim=1)
        good=(scores[:,0]>=5.0)&(scores[:,0]-scores[:,1]>.9)&(data['ratio']>.42)
        ids=poses[:,0]
        labels=targets[ids].clone()
        labels[support[torch.arange(len(ids)),ids]<.45]=6
        perm=torch.tensor(PERM).argsort(1)[ids]
        print(i,len(ids),int(good.sum()),torch.bincount(torch.tensor(FACE)[ids[good]],minlength=6).tolist(),flush=True)
        torch.save(dict(y=labels[good],face=torch.tensor(FACE)[ids[good]],truth=truth,
                        index=torch.where(good)[0],perm=perm[good]),OUT/f'target{i}.pt')
if __name__=='__main__': main()
