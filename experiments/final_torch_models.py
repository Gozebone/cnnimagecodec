"""PyTorch model definitions and inference for the final L1 + CHW codec.

Loads the Keras baseline weights converted by experiments/convert_keras_weights.py
and provides the original adaptive entropy coder for bpp evaluation.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity as ssim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = H = 128
N3 = 16


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_images(folder, limit=None):
    names = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')],
                   key=lambda s: int(os.path.splitext(s)[0]))
    if limit:
        names = names[:limit]
    x = np.zeros((len(names), H, W, 3), dtype=np.float32)
    for i, name in enumerate(names):
        im = Image.open(os.path.join(folder, name)).convert('RGB')
        x[i] = np.asarray(im, dtype=np.float32) / 255.0
    return names, x


def to_tensor(x):
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------
# model (exact architecture of the Keras baseline)
# --------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, k, padding=k // 2)
        self.b1 = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.99)
        self.c2 = nn.Conv2d(cout, cout, k, padding=k // 2)
        self.b2 = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.99)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.skip_bn = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.99) if cin != cout else nn.Identity()

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = self.skip_bn(self.skip(x)) if not isinstance(self.skip, nn.Identity) else x
        return F.relu(y + s)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 128, 7, padding=3)
        self.bn1 = nn.BatchNorm2d(128, eps=1e-3, momentum=0.99)
        self.res1 = ResBlock(128, 128, 5)
        self.res2 = ResBlock(128, 32, 5)
        self.res3 = ResBlock(32, 16, 3)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.res1(x)
        x = self.pool(x)
        x = self.res2(x)
        x = self.pool(x)
        x = self.res3(x)
        return self.pool(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16, eps=1e-3, momentum=0.99)
        self.conv2 = nn.Conv2d(16, 32, 5, padding=2)
        self.bn2 = nn.BatchNorm2d(32, eps=1e-3, momentum=0.99)
        self.conv3 = nn.Conv2d(32, 128, 7, padding=3)
        self.bn3 = nn.BatchNorm2d(128, eps=1e-3, momentum=0.99)
        self.out = nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, z):
        x = F.relu(self.bn1(self.conv1(F.interpolate(z, scale_factor=2, mode='nearest'))))
        x = F.relu(self.bn2(self.conv2(F.interpolate(x, scale_factor=2, mode='nearest'))))
        x = F.relu(self.bn3(self.conv3(F.interpolate(x, scale_factor=2, mode='nearest'))))
        return torch.sigmoid(self.out(x))


# --------------------------------------------------------------------------
# Keras weight loading
# --------------------------------------------------------------------------
def _set_conv(module, arrays, prefix, i):
    k = torch.from_numpy(np.transpose(arrays[f'{prefix}_conv_{i}_k'], (3, 2, 0, 1)).copy())
    b = torch.from_numpy(arrays[f'{prefix}_conv_{i}_b'].copy())
    module.weight.data.copy_(k); module.bias.data.copy_(b)


def _set_bn(module, arrays, prefix, i):
    st = dict(weight=torch.from_numpy(arrays[f'{prefix}_bn_{i}_g'].copy()),
              bias=torch.from_numpy(arrays[f'{prefix}_bn_{i}_b'].copy()),
              running_mean=torch.from_numpy(arrays[f'{prefix}_bn_{i}_m'].copy()),
              running_var=torch.from_numpy(arrays[f'{prefix}_bn_{i}_v'].copy()))
    for k, v in st.items():
        getattr(module, k).data.copy_(v)


def load_enc_dec(b, device):
    d = np.load(os.path.join(ROOT, f'models/torch_weights_b{b}.npz'))
    a = {k: d[k] for k in d.files}
    enc = Encoder()
    _set_conv(enc.conv1, a, 'enc', 0); _set_bn(enc.bn1, a, 'enc', 0)
    # residual blocks: conv order c1,c2,(skip); bn order b1,b2,(skip_bn)
    _set_conv(enc.res1.c1, a, 'enc', 1); _set_bn(enc.res1.b1, a, 'enc', 1)
    _set_conv(enc.res1.c2, a, 'enc', 2); _set_bn(enc.res1.b2, a, 'enc', 2)
    _set_conv(enc.res2.c1, a, 'enc', 3); _set_bn(enc.res2.b1, a, 'enc', 3)
    _set_conv(enc.res2.c2, a, 'enc', 4); _set_bn(enc.res2.b2, a, 'enc', 4)
    _set_conv(enc.res2.skip, a, 'enc', 5); _set_bn(enc.res2.skip_bn, a, 'enc', 5)
    _set_conv(enc.res3.c1, a, 'enc', 6); _set_bn(enc.res3.b1, a, 'enc', 6)
    _set_conv(enc.res3.c2, a, 'enc', 7); _set_bn(enc.res3.b2, a, 'enc', 7)
    _set_conv(enc.res3.skip, a, 'enc', 8); _set_bn(enc.res3.skip_bn, a, 'enc', 8)

    dec = Decoder()
    _set_conv(dec.conv1, a, 'dec', 0); _set_bn(dec.bn1, a, 'dec', 0)
    _set_conv(dec.conv2, a, 'dec', 1); _set_bn(dec.bn2, a, 'dec', 1)
    _set_conv(dec.conv3, a, 'dec', 2); _set_bn(dec.bn3, a, 'dec', 2)
    _set_conv(dec.out, a, 'dec', 3)
    return enc.to(device), dec.to(device)



# --------------------------------------------------------------------------
# original arithmetic coder (no numba)
# --------------------------------------------------------------------------
TOP = 1 << 24
MASK = 0xFFFFFFFF
BOTTOM = TOP >> 8


class ArithmeticEncoder:
    def __init__(self):
        self.low = 0; self.rng = MASK; self.out = bytearray()
    def write(self, freqs, symbol, alphabet):
        total = int(freqs[alphabet]); cum = int(np.sum(freqs[:symbol]))
        r = self.rng // total
        self.low = (self.low + cum * r) & MASK; self.rng = r * int(freqs[symbol])
        while True:
            if (self.low ^ ((self.low + self.rng) & MASK)) < TOP:
                self.out.append((self.low >> 24) & 0xFF); self.low = (self.low << 8) & MASK; self.rng = (self.rng << 8) & MASK
            elif self.rng < BOTTOM:
                self.rng = (-self.low) & (BOTTOM - 1)
                self.out.append((self.low >> 24) & 0xFF); self.low = (self.low << 8) & MASK; self.rng = (self.rng << 8) & MASK
            else:
                break
    def finish(self):
        for _ in range(4):
            self.out.append((self.low >> 24) & 0xFF); self.low = (self.low << 8) & MASK


def baseline_bpp(q, b):
    A = 1 << b
    freqs = np.ones((A * N3, A + 1), dtype=np.int64); freqs[:, A] = A
    enc = ArithmeticEncoder(); hist = 0
    for z in range(N3):
        for h in range(N3):
            for w in range(N3):
                s = int(q[z, h, w]); ctx = N3 * hist + w
                enc.write(freqs[ctx], s, A)
                freqs[ctx, s] += 1; freqs[ctx, A] += 1; hist = s
    enc.finish()
    return len(enc.out) * 8 / (W * H)


# --------------------------------------------------------------------------
# evaluate
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(enc, dec, xtest, b, device):
    enc.eval(); dec.eval()
    x = to_tensor(xtest).to(device)
    z = enc(x)
    bpps, recs = [], []
    for i in range(len(xtest)):
        m = z[i].max()
        qi = torch.clamp(z[i] / m, 0, 1 - 1e-7) * (2 ** b)
        qi = qi.floor().to(torch.int64).cpu().numpy()
        bpps.append(baseline_bpp(qi, b))
        dq = (qi.astype(np.float32) / (2 ** b) + 1.0 / (2 ** (b + 1))) * float(m)
        recs.append(torch.from_numpy(dq).unsqueeze(0).to(device))
    rec = dec(torch.cat(recs, 0)).cpu().numpy().transpose(0, 2, 3, 1)
    ssims = np.array([sum(ssim(xtest[i, :, :, c], rec[i, :, :, c], data_range=1.0)
                          for c in range(3)) / 3 for i in range(len(xtest))])
    return np.array(bpps), ssims, rec


