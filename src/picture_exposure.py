"""Estimate six camera exposure transforms from an inferred face adjacency graph."""
import numpy as np


def fit_exposure(patches, state):
    # Each observed face shares one illumination setting, even when its tiles
    # end up on six different faces. Sample only cross-observation seams.
    dst = np.argsort(state.tile_ids)
    upright = [np.rot90(patches[i], state.oris[i]) for i in dst]
    rows = []
    for i, im in enumerate(upright):
        for d, enabled in ((1,i%3<2),(3,i%9<6)):
            if not enabled or dst[i]//9 == dst[i+d]//9:
                continue
            other = upright[i+d]
            a,b = (im,other) if d==1 else (im.transpose(1,0,2),other.transpose(1,0,2))
            rows.append((dst[i]//9,dst[i+d]//9,a[:,-3:].mean(1),b[:,:3].mean(1)))
    if len(rows)<12:
        return None
    # Unknowns per channel are 6 relative gains and 6 offsets, regularized
    # toward the identity. Robust residuals suppress genuine scene edges.
    mat = np.zeros((3,len(rows),len(rows[0][2]),12))
    for i,(left,right,a,b) in enumerate(rows):
        mat[:,i,:,left] = a.T/255
        mat[:,i,:,right] = -b.T/255
        mat[:,i,:,6+left] = 1
        mat[:,i,:,6+right] = -1
    mat = mat.reshape(3,-1,12)
    coeff = np.zeros((3,12,1))
    coeff[:,:6] = 1
    prior = np.diag([2.0]*6+[10.0]*6)
    rhs = prior@coeff
    start = np.median(np.abs(mat@coeff))
    if start<.025:
        return None
    for sigma in (.14,.08,.055,.04,.035):
        error = mat@coeff
        weights = 1 / (1 + (error/sigma)**2)
        coeff = np.linalg.solve(mat.transpose(0,2,1)@(mat*weights)+prior,rhs)
        coeff[:,:6] /= coeff[:,:6].mean(1,keepdims=True)
        coeff[:,6:] -= coeff[:,6:].mean(1,keepdims=True)
    if np.median(np.abs(mat@coeff)) > start*.84:
        return None
    gains, offsets = np.split(coeff[:,:,0].T,2)
    return np.clip(gains,.65,1.5), np.clip(offsets*255,-32,32)


def correct_exposure(patches, params):
    if params is None:
        return patches
    gain, bias = params
    return [np.clip(p*gain[i//9]+bias[i//9],0,255).round().astype(np.uint8)
            for i,p in enumerate(patches)]
