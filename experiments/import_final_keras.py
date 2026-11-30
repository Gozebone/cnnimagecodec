"""Import the PyTorch L1 weights into Keras .h5 models."""
import os, sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from keras_models import build_ae
from codec_utils import load_images, dequantize, ssim_dataset, baseline_encode

CONV_ENC = 9
BN_ENC = 9
CONV_DEC = 4
BN_DEC = 3


def set_enc_dec(enc, dec, d):
    ci = bi = 0
    for layer in enc.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        if layer.__class__.__name__ == 'Conv2D':
            k = d[f'enc_conv_{ci}_k']; b = d[f'enc_conv_{ci}_b']; ci += 1
            layer.set_weights([k, b])
        elif layer.__class__.__name__ == 'BatchNormalization':
            g = d[f'enc_bn_{bi}_g']; b = d[f'enc_bn_{bi}_b']
            m = d[f'enc_bn_{bi}_m']; v = d[f'enc_bn_{bi}_v']; bi += 1
            layer.set_weights([g, b, m, v])
    assert ci == CONV_ENC and bi == BN_ENC
    ci = bi = 0
    for layer in dec.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        if layer.__class__.__name__ == 'Conv2D':
            k = d[f'dec_conv_{ci}_k']; b = d[f'dec_conv_{ci}_b']; ci += 1
            layer.set_weights([k, b])
        elif layer.__class__.__name__ == 'BatchNormalization':
            g = d[f'dec_bn_{bi}_g']; b = d[f'dec_bn_{bi}_b']
            m = d[f'dec_bn_{bi}_m']; v = d[f'dec_bn_{bi}_v']; bi += 1
            layer.set_weights([g, b, m, v])
    assert ci == CONV_DEC and bi == BN_DEC


def main():
    _, test = load_images(os.path.join(ROOT, 'test'), 20)
    for b in [1, 2, 3, 4]:
        export_path = os.path.join(ROOT, f'models/final_export_b{b}.npz')
        if not os.path.exists(export_path):
            raise FileNotFoundError('Missing %s; run experiments/export_final_weights.py first' % export_path)
        d = np.load(export_path)
        enc, dec, _ = build_ae(b)
        set_enc_dec(enc, dec, d)
        enc.save(os.path.join(ROOT, f'models/encoder_l1_1_{b}.h5'))
        dec.save(os.path.join(ROOT, f'models/decoder_l1_1_{b}.h5'))
        z = enc.predict(test, batch_size=20, verbose=0)
        bpp = []
        qs = []; ms = []
        for i in range(len(test)):
            m = np.max(z[i]); q = np.clip(z[i] / m, 0, 1 - 1e-7) * (2 ** b)
            q = q.astype(np.int32); qs.append(q); ms.append(m)
            bpp.append(len(baseline_encode(q.transpose(2, 0, 1), b)) * 8 / (128 * 128))
        lat = dequantize(np.array(qs), np.array(ms), b)
        rec = dec.predict(lat, batch_size=20, verbose=0)
        print('b=%d Keras check: bpp=%.4f SSIM=%.4f' % (b, np.mean(bpp), ssim_dataset(test, rec).mean()))


if __name__ == '__main__':
    main()
