"""Shared helpers: image I/O, latent quantization, metrics and JPEG matching."""
import io
import os
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from RangeCoder import ArithmeticEncoder, ArithmeticDecoder

W = H = 128
N3 = 16


def load_images(folder, n=None):
    """Load PNGs sorted numerically (1.png, 2.png, ...), return [N,128,128,3]."""
    names = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')],
                   key=lambda s: int(os.path.splitext(s)[0]))
    if n is not None:
        names = names[:n]
    x = np.zeros([len(names), W, H, 3])
    for i, name in enumerate(names):
        im = Image.open(os.path.join(folder, name)).convert('RGB')
        x[i] = np.array(im.getdata()).reshape(im.size[0], im.size[1], 3)
    return names, x / 255.0


def quantize_latents(encoder, images, b):
    """Reference quantization: per-image max scaling + uniform b-bit quantizer.

    Returns (latents, scales, symbols).  The encoder is deterministic.
    """
    lat = encoder.predict(images, batch_size=20, verbose=0)
    scales = np.zeros(len(images), np.float32)
    q = np.zeros(lat.shape, np.int32)
    for i in range(len(images)):
        scales[i] = np.max(lat[i])
        z = np.clip(lat[i] / scales[i], 0.0, 0.9999999)
        q[i] = (z * (2 ** b)).astype(np.int32)
    return lat, scales, q


def dequantize(q, scales, b):
    """Reconstruct latent values; the coder sends no extra side information."""
    shift = 1.0 / (2 ** (b + 1))
    out = np.zeros(q.shape, np.float64)
    for i in range(len(q)):
        out[i] = (q[i].astype(np.float64) / (2 ** b) + shift) * scales[i]
    return out


def ssim_rgb(original, reconstructed):
    return sum(ssim(original[:, :, c], reconstructed[:, :, c], data_range=1.0)
               for c in range(3)) / 3.0


def ssim_dataset(originals, reconstructed):
    return np.array([ssim_rgb(originals[i], reconstructed[i])
                     for i in range(len(originals))])


# ---------------------------------------------------------------------------
# Reference (baseline) entropy coder: one context = previous raster symbol
# and the current column index.  Kept here so that the comparison can be
# reproduced even though the improved codec does not use it.
# ---------------------------------------------------------------------------
def baseline_encode(symbols, b):
    A = 1 << b
    freqs = np.ones((A * N3, A + 1), dtype=np.int64)
    freqs[:, A] = A
    buf = io.BytesIO()
    enc = ArithmeticEncoder(16, buf)
    history = 0
    for z in range(N3):
        for h in range(N3):
            for w in range(N3):
                s = int(symbols[z, h, w])
                ctx = N3 * history + w
                enc.write(freqs[ctx], s, A)
                freqs[ctx, s] += 1
                freqs[ctx, A] += 1
                history = s
    enc.finish()
    return buf.getvalue()


def baseline_decode(data, b):
    A = 1 << b
    freqs = np.ones((A * N3, A + 1), dtype=np.int64)
    freqs[:, A] = A
    cumfreqs = np.zeros(A + 1, dtype=np.int64)
    dec = ArithmeticDecoder(16, io.BytesIO(data))
    out = np.zeros((N3, N3, N3), dtype=np.uint8)
    history = 0
    for z in range(N3):
        for h in range(N3):
            for w in range(N3):
                ctx = N3 * history + w
                row = freqs[ctx]
                cum = 0
                for i in range(A):
                    cumfreqs[i] = cum
                    cum += row[i]
                cumfreqs[A] = cum
                s = dec.read(row, cumfreqs, A)
                out[z, h, w] = s
                freqs[ctx, s] += 1
                freqs[ctx, A] += 1
                history = s
    return out


# ---------------------------------------------------------------------------
# JPEG anchor matched to the rate of the codec under test.
# ---------------------------------------------------------------------------
def jpeg_at_bpp(image01, target_bpp):
    """Return (quality, bpp, ssim, image) for the JPEG quality closest to target."""
    arr = (image01 * 255).astype(np.uint8)
    image = Image.fromarray(arr, 'RGB')
    width, height = image.size
    best = None
    for quality in range(101):
        buf = io.BytesIO()
        image.save(buf, 'JPEG', quality=quality)
        bpp = len(buf.getvalue()) * 8 / (width * height)
        if best is None or abs(bpp - target_bpp) < abs(best[1] - target_bpp):
            dec = Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
            rec = np.asarray(dec, dtype=np.float64) / 255.0
            best = (quality, bpp, ssim_rgb(image01, rec), rec)
    return best
