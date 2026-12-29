"""Camera-adapted sticker readout. Keep the original occlusion and logo estimates."""
import numpy as np
from scipy.special import expit, softmax


class CameraStickers:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as weights:
            self.layers = [(weights[name+'.weight'].T, weights[name+'.bias'])
                           for name in ('patch.0','patch.2','read_color.0','read_color.2')]

    def probabilities(self, patch):
        cells = patch.reshape(3,32,3,32,3).transpose(0,2,1,3,4).reshape(9,32,32,3)
        x = cells[:,6:27:5,6:27:5].reshape(9,25,3).astype('f')/255.
        h = np.concatenate([x.reshape(9,75),x.mean(1),x.std(1,ddof=1)],axis=1)
        for weight,bias in self.layers[:-1]:
            h = h @ weight + bias
            h *= expit(h)
        weight,bias = self.layers[-1]
        return softmax(h @ weight + bias,axis=-1)

    def __call__(self, patch, raw):
        p = self.probabilities(patch)[:,[1,4]]
        # Redistribute the measured red/orange evidence only. The net cannot
        # manufacture additional visible area or replace a non-warm sticker.
        warm = raw[:,[1,4]]
        out = raw.copy()
        out[:,[1,4]] = warm + .85*(p*warm.sum(1,keepdims=True) - warm*p.sum(1,keepdims=True))
        return out
