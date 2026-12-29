"""CPU invariants for alignment and color prompts without rendering or model downloads."""
from itertools import product

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from active_spatial_memory import ActiveMemory
from temporal_cube import Camera
from train_spatial_alignment import features, posterior
from train_spatial_memory import CubeMemory


def check():
    torch.manual_seed(872)
    torch.set_num_threads(1)
    net = CubeMemory()
    # Check the full forward/backward posterior against all 1,176 three-view paths.
    x = torch.randn(1, 3, 24, dtype=torch.float64)
    a = torch.randn(1, 2, 7, dtype=torch.float64)
    paths = []
    for i, u, v in product(range(24), range(7), range(7)):
        j = int(net.transition[i,u])
        k = int(net.transition[j,v])
        paths.append(((i,j,k), x[0,0,i]+x[0,1,j]+x[0,2,k]+a[0,0,u]+a[0,1,v]))
    expected = torch.zeros_like(x[0])
    for (path, _), p in zip(paths, torch.stack([r[1] for r in paths]).softmax(0)):
        expected[torch.arange(3), list(path)] += p
    torch.testing.assert_close(posterior(x, a, net.transition)[0].exp(), expected)
    # A single view without history may not give itself a matching vote.
    batch = dict(pose=x[:, :1].float(), motion=x[:, :1].float(),
                 action=a[:, :0].float(), turns=a[:, :0].float())
    obs = (None, torch.randn(1,1,3,9,6), torch.ones(1,1,3,9,1), torch.rand(1,1,9,6))
    f = features(net, batch, obs)['x']
    assert f[...,5:10].abs().max() == 0
    # Any completely unseen face should be requested ahead of the five seen ones.
    state = torch.ones(6,54,71)
    state[:, :, -7:-1] /= 6
    for i in range(6):
        state[i, i*9:(i+1)*9] = 0
    assert torch.equal(ActiveMemory.request(state, torch.zeros(6,54,6))[:,0], torch.arange(6))
    from eval_active_spin import Operator
    cam = Camera('cpu')
    op = Operator(cam)
    rot = Rotation.from_rotvec(op.rotvec).as_matrix()
    np.testing.assert_allclose(rot[None] @ cam.poses.numpy()[:, None], cam.poses[cam.trans].numpy(), atol=1e-6)
    starts = torch.arange(24).repeat_interleave(6)
    goal = torch.arange(6).repeat(24)
    targets = torch.stack([goal, (goal+3)%6], 1)
    poses, acts = op.walk(starts, targets)
    assert torch.equal(cam.trans[poses[:, :-1], acts], poses[:, 1:])
    for i in range(2):
        assert (cam.front[poses[:, 7*i:7*i+3]] == targets[:, i:i+1]).any(1).all()
    print('Posterior, own-vote exclusion, queries, rotation matrices and legal walks passed.')


if __name__ == '__main__':
    check()
