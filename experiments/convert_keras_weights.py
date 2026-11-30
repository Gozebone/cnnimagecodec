"""Convert Keras encoder/decoder weights to role-keyed .npz for PyTorch."""
import os
import numpy as np
from tensorflow import keras

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def split_weights(model):
    convs, bns = [], []
    for layer in model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        if layer.__class__.__name__ == 'Conv2D':
            convs.append(ws)  # [kernel, bias]
        elif layer.__class__.__name__ == 'BatchNormalization':
            bns.append(ws)    # [gamma, beta, mean, var]
    return convs, bns


for b in [1, 2, 3, 4]:
    enc = keras.models.load_model(os.path.join(ROOT, f'models/encoder_1_{b}.h5'), compile=False)
    dec = keras.models.load_model(os.path.join(ROOT, f'models/decoder_1_{b}.h5'), compile=False)
    ec, eb = split_weights(enc)
    dc, db = split_weights(dec)
    arrays = {}
    for i, (k, bias) in enumerate(ec):
        arrays[f'enc_conv_{i}_k'] = k
        arrays[f'enc_conv_{i}_b'] = bias
    for i, (g, beta, mean, var) in enumerate(eb):
        arrays[f'enc_bn_{i}_g'] = g
        arrays[f'enc_bn_{i}_b'] = beta
        arrays[f'enc_bn_{i}_m'] = mean
        arrays[f'enc_bn_{i}_v'] = var
    for i, (k, bias) in enumerate(dc):
        arrays[f'dec_conv_{i}_k'] = k
        arrays[f'dec_conv_{i}_b'] = bias
    for i, (g, beta, mean, var) in enumerate(db):
        arrays[f'dec_bn_{i}_g'] = g
        arrays[f'dec_bn_{i}_b'] = beta
        arrays[f'dec_bn_{i}_m'] = mean
        arrays[f'dec_bn_{i}_v'] = var
    path = os.path.join(ROOT, f'models/torch_weights_b{b}.npz')
    np.savez(path, **arrays)
    print('b=%d enc convs=%d bns=%d | dec convs=%d bns=%d -> %s'
          % (b, len(ec), len(eb), len(dc), len(db), path))
