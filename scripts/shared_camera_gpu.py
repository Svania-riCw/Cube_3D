"""Bound the PyTorch allocator of a single shared GPU step and report usage."""
import os
import socket
import torch


def limit(mib):
    free,total=torch.cuda.mem_get_info()
    if free < (mib+3072)*2**20:
        raise RuntimeError('Insufficient headroom on shared GPU')
    torch.cuda.set_per_process_memory_fraction(mib*2**20/total)
    print('shared',socket.gethostname(),os.environ.get('CUDA_VISIBLE_DEVICES'),
          'free MiB',free//2**20,'allocator limit MiB',mib,flush=True)


def usage():
    torch.cuda.synchronize()
    return dict(host=socket.gethostname(),card=os.environ.get('CUDA_VISIBLE_DEVICES'),
                step=os.environ.get('SLURM_STEP_ID'),pid=os.getpid(),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20,1))
