"""The recognizer sees six unlabelled views, shuffled and independently rolled."""
import torch


def scramble_views(x,y,seed):
    if len(x)%6:
        raise ValueError('Expected complete six-view groups')
    rng=torch.Generator(device=x.device).manual_seed(seed)
    perm=torch.rand((len(x)//6,6),device=x.device,generator=rng).argsort(1)
    idx=(perm+6*torch.arange(len(perm),device=x.device)[:,None]).flatten()
    turns=torch.randint(4,(len(x),),device=x.device,generator=rng)
    images,labels=x[idx],y[idx]
    # Only RGB is passed to the reader. Labels receive the identical image-plane operation.
    for k in (1,2,3):
        m=turns==k
        images[m]=images[m].rot90(k,(1,2))
        labels[m]=labels[m].view(-1,3,3).rot90(k,(1,2)).reshape(-1,9)
    return images,labels
