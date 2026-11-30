"""Final evaluation: L1 fine-tuning + CHW scan order (Keras models).

The baseline uses the original codec (latent in HWC order).  The final codec
uses the same adaptive coder but traverses the latent in CHW order, which is a
pure scan-order change (no train priors, no context extension).
"""
import io
import json
import os
import numpy as np
from matplotlib import pyplot as plt
from tensorflow import keras
from scipy.interpolate import PchipInterpolator

from codec_utils import load_images, dequantize, ssim_dataset, ssim_rgb, baseline_encode, jpeg_at_bpp
from bj_delta import bj_delta

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'results')
W = H = 128
NIMG = 20


def run_model(folder, b, test, order):
    enc = keras.models.load_model(os.path.join(ROOT, f'models/encoder_{folder}_{b}.h5'), compile=False)
    dec = keras.models.load_model(os.path.join(ROOT, f'models/decoder_{folder}_{b}.h5'), compile=False)
    z = enc.predict(test, batch_size=NIMG, verbose=0)
    bpps, qs, ms = [], [], []
    for i in range(NIMG):
        m = np.max(z[i])
        q = np.clip(z[i] / m, 0, 1 - 1e-7) * (2 ** b)
        q = q.astype(np.int32)
        qs.append(q); ms.append(m)
        coded = q if order == 'hwc' else q.transpose(2, 0, 1)
        bpps.append(len(baseline_encode(coded, b)) * 8 / (W * H))
    rec = dec.predict(dequantize(np.array(qs), np.array(ms), b), batch_size=NIMG, verbose=0)
    return np.array(bpps), ssim_dataset(test, rec), rec


def main():
    os.makedirs(OUT, exist_ok=True)
    names, test = load_images(os.path.join(ROOT, 'test'), NIMG)
    result = {'b': {}, 'summary': {}}
    recs = {}
    for b in [1, 2, 3, 4]:
        # baseline: original HWC traversal
        bpp_base, ssim_base, _ = run_model('1', b, test, 'hwc')
        # final: L1 weights; CHW traversal for entropy coding
        bpp_fin, ssim_fin, rec = run_model('l1_1', b, test, 'chw')
        recs[b] = rec
        jpeg = []
        for i in range(NIMG):
            q, bpp, s, r = jpeg_at_bpp(test[i], bpp_fin[i])
            jpeg.append(dict(quality=q, bpp=bpp, ssim=s))
        result['b'][str(b)] = dict(
            bpp_baseline=bpp_base.tolist(), ssim_baseline=ssim_base.tolist(),
            bpp_final=bpp_fin.tolist(), ssim_final=ssim_fin.tolist(),
            jpeg=jpeg)
        print('b=%d: base %.4f/%.4f  final %.4f/%.4f  gain %.2f%%'
              % (b, bpp_base.mean(), ssim_base.mean(), bpp_fin.mean(), ssim_fin.mean(),
                 100 * (1 - bpp_fin.mean() / bpp_base.mean())))
    b_list = [1, 2, 3, 4]
    bpp0 = np.array([np.mean(result['b'][str(b)]['bpp_baseline']) for b in b_list])
    p0 = np.array([np.mean(result['b'][str(b)]['ssim_baseline']) for b in b_list])
    bpp1 = np.array([np.mean(result['b'][str(b)]['bpp_final']) for b in b_list])
    p1 = np.array([np.mean(result['b'][str(b)]['ssim_final']) for b in b_list])
    jb = np.array([np.mean([x['bpp'] for x in result['b'][str(b)]['jpeg']]) for b in b_list])
    js = np.array([np.mean([x['ssim'] for x in result['b'][str(b)]['jpeg']]) for b in b_list])
    # PCHIP BD-rate, all and restricted to bpp 0.2..0.9
    Pg = np.linspace(max(p0.min(), p1.min()), min(p0.max(), p1.max()), 200001)
    R0 = np.exp(PchipInterpolator(p0, np.log(bpp0))(Pg))
    R1 = np.exp(PchipInterpolator(p1, np.log(bpp1))(Pg))
    mask = (R0 >= 0.2) & (R0 <= 0.9) & (R1 >= 0.2) & (R1 <= 0.9)
    bd_range = (1 - np.exp((np.log(R1[mask]) - np.log(R0[mask])).mean())) * 100
    bd_all = (1 - np.exp((PchipInterpolator(p1, np.log(bpp1))(Pg) -
                          PchipInterpolator(p0, np.log(bpp0))(Pg)).mean())) * 100
    g0 = PchipInterpolator(bpp0, p0); g1 = PchipInterpolator(bpp1, p1)
    xx = np.linspace(max(bpp0.min(), bpp1.min()), min(bpp0.max(), bpp1.max()), 200001)
    m = (xx >= 0.2) & (xx <= 0.9)
    bd_ssim = (g1(xx[m]) - g0(xx[m])).mean()
    result['summary'] = dict(b=b_list, bpp_baseline=bpp0.tolist(), ssim_baseline=p0.tolist(),
                             bpp_final=bpp1.tolist(), ssim_final=p1.tolist(),
                             jpeg_bpp=jb.tolist(), jpeg_ssim=js.tolist(),
                             bd_rate_pchip=float(bd_all), bd_rate_pchip_range=float(bd_range),
                             bd_ssim_pchip_range=float(bd_ssim),
                             bd_rate_bj=float(bj_delta(bpp0, p0, bpp1, p1, mode=1)))
    print('BD-rate PCHIP all %.2f%%, range 0.2-0.9 %.2f%%, BD-SSIM range %+.4f'
          % (bd_all, bd_range, bd_ssim))
    json.dump(result, open(os.path.join(OUT, 'results_final.json'), 'w'), indent=1)

    # RD plot
    plt.rcParams.update({'font.size': 11})
    plt.figure(figsize=(7.2, 4.4))
    plt.plot(bpp0, p0, 'o-', label='AE baseline', color='#e6550d')
    plt.plot(bpp1, p1, 'D-', label='AE + L1 + CHW', color='#d62728')
    plt.plot(jb, js, '^--', label='JPEG at the same rate', color='#6baed6')
    for b, x, y in zip(b_list, bpp1, p1):
        plt.annotate('b=%d' % b, (x, y), textcoords='offset points', xytext=(7, -13), fontsize=9)
    plt.xlabel('bpp'); plt.ylabel('SSIM'); plt.grid(alpha=0.5); plt.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'rd_performance.png'), dpi=250); plt.close()

    # Per-image table + savings (b=2)
    d = result['b']['2']
    rows = []
    for i in range(NIMG):
        gain = 100 * (1 - d['bpp_final'][i] / d['bpp_baseline'][i])
        rows.append(dict(i=i, bpp_base=d['bpp_baseline'][i], bpp_final=d['bpp_final'][i],
                         gain=gain, ssim=d['ssim_final'][i], jpeg_bpp=d['jpeg'][i]['bpp'],
                         jpeg_ssim=d['jpeg'][i]['ssim'], jpeg_q=d['jpeg'][i]['quality']))
    with open(os.path.join(OUT, 'table_b2.csv'), 'w') as f:
        f.write('i,bpp_base,bpp_final,gain_pct,ssim,jpeg_bpp,jpeg_ssim,jpeg_q\n')
        for r in rows:
            f.write('%d,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f,%d\n' %
                    (r['i'], r['bpp_base'], r['bpp_final'], r['gain'], r['ssim'],
                     r['jpeg_bpp'], r['jpeg_ssim'], r['jpeg_q']))
    gains = np.array([r['gain'] for r in rows])
    order = np.argsort(gains)
    plt.figure(figsize=(8.5, 3.4))
    plt.bar(np.arange(NIMG), gains, color=['#d62728' if g < np.median(gains) else '#2ca02c' for g in gains])
    plt.axhline(gains.mean(), color='black', linestyle='--', label='mean %.2f%%' % gains.mean())
    plt.xticks(np.arange(NIMG), [str(i + 1) for i in range(NIMG)], fontsize=7)
    plt.xlabel('test image'); plt.ylabel('bitrate saving, %'); plt.legend(); plt.grid(axis='y', alpha=0.4)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, 'bpp_savings.png'), dpi=250); plt.close()

    # Visual grids
    def grid(indices, filename, title):
        n = len(indices); fig, axes = plt.subplots(3, n, figsize=(1.9 * n, 6.0))
        if n == 1: axes = axes[:, None]
        for col, i in enumerate(indices):
            r = rows[i]
            axes[0, col].imshow(test[i]); axes[0, col].set_title('image %d' % (i + 1), fontsize=9); axes[0, col].axis('off')
            axes[1, col].imshow(np.clip(recs[2][i], 0, 1))
            axes[1, col].set_title('Q=%.3f  bpp=%.3f' % (r['ssim'], r['bpp_final']), fontsize=8); axes[1, col].axis('off')
            jr = jpeg_at_bpp(test[i], r['bpp_final'])[3]
            axes[2, col].imshow(np.clip(jr, 0, 1))
            axes[2, col].set_title('Q=%.3f  bpp=%.3f' % (r['jpeg_ssim'], r['jpeg_bpp']), fontsize=8); axes[2, col].axis('off')
        axes[0, 0].text(-0.42, 0.5, 'RAW', transform=axes[0, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10)
        axes[1, 0].text(-0.42, 0.5, 'PROPOSED', transform=axes[1, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10)
        axes[2, 0].text(-0.42, 0.5, 'JPEG', transform=axes[2, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10)
        fig.suptitle(title, fontsize=11); plt.tight_layout()
        plt.savefig(os.path.join(OUT, filename), dpi=220, bbox_inches='tight'); plt.close()

    grid(list(range(5)), 'visual_first5.png', 'b=2: proposed codec vs JPEG at the same bitrate')
    delta = np.array([r['ssim'] - r['jpeg_ssim'] for r in rows])
    grid(list(np.argsort(-delta)[:4]), 'extreme_best.png', 'b=2: largest SSIM advantage over JPEG')
    grid(list(np.argsort(delta)[:4]), 'extreme_worst.png', 'b=2: smallest SSIM advantage over JPEG')

    def rate_grid(indices, filename, title):
        fig, axes = plt.subplots(2, len(indices), figsize=(1.9 * len(indices), 4.1))
        for col, i in enumerate(indices):
            r = rows[i]
            axes[0, col].imshow(test[i]); axes[0, col].set_title('image %d' % (i + 1), fontsize=9); axes[0, col].axis('off')
            axes[1, col].imshow(np.clip(recs[2][i], 0, 1))
            axes[1, col].set_title('%.3f -> %.3f bpp (-%.1f%%)' % (r['bpp_base'], r['bpp_final'], r['gain']), fontsize=8)
            axes[1, col].axis('off')
        axes[0, 0].text(-0.36, 0.5, 'RAW', transform=axes[0, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10)
        axes[1, 0].text(-0.36, 0.5, 'PROPOSED', transform=axes[1, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10)
        fig.suptitle(title, fontsize=11); plt.tight_layout()
        plt.savefig(os.path.join(OUT, filename), dpi=220, bbox_inches='tight'); plt.close()

    rate_grid(list(order[-4:][::-1]), 'rate_best.png', 'b=2: largest bitrate savings')
    rate_grid(list(order[:4]), 'rate_worst.png', 'b=2: smallest bitrate savings')


if __name__ == '__main__':
    main()
