"""Allowed-loss pilot: L1/Charbonnier fine-tuning, continuous noise, no augmentation."""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from final_torch_models import load_images, to_tensor, load_enc_dec, evaluate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--loss', default='l1', choices=['l1', 'mse_l1', 'mse'])
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, vars(args))

    _, xtr_all = load_images(os.path.join(ROOT, 'train'))
    _, xte = load_images(os.path.join(ROOT, 'test'), 20)
    xtr, xval = xtr_all[:-20], xtr_all[-20:]
    xtr_t = to_tensor(xtr).to(device); xval_t = to_tensor(xval).to(device)
    weights = os.path.join(ROOT, f'models/torch_weights_b{args.b}.npz')
    if not os.path.exists(weights):
        print('Missing %s; converting baseline Keras weights ...' % weights)
        subprocess.run([sys.executable, os.path.join(ROOT, 'experiments/convert_keras_weights.py')], check=True)
    if not os.path.exists(weights):
        raise FileNotFoundError('Conversion did not create ' + weights)
    enc, dec = load_enc_dec(args.b, device)
    bpp0, ssim0, _ = evaluate(enc, dec, xte, args.b, device)
    print('before: bpp=%.4f SSIM=%.4f' % (bpp0.mean(), ssim0.mean()))

    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8, min_lr=1e-6)
    best = 1e9; best_state = None; best_epoch = -1; wait = 0
    n = len(xtr_t)
    for epoch in range(1, args.epochs + 1):
        enc.train(); dec.train()
        perm = torch.randperm(n, device=device)
        total = 0.0; nb = 0
        for st in range(0, n, args.batch):
            xb = xtr_t[perm[st:st + args.batch]]
            z = enc(xb)
            m = z.amax().detach()
            zn = z + (torch.rand_like(z) * 2 - 1) * (m / (2 ** (args.b + 1)))
            out = dec(zn)
            if args.loss == 'l1':
                loss = F.l1_loss(out, xb)
            elif args.loss == 'mse':
                loss = F.mse_loss(out, xb)
            else:
                loss = F.l1_loss(out, xb) + 0.5 * F.mse_loss(out, xb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            total += loss.item(); nb += 1
        enc.eval(); dec.eval()
        with torch.no_grad():
            zv = enc(xval_t)
            outv = dec(zv)
            val = F.mse_loss(outv, xval_t).item()
        sched.step(val)
        print('epoch %3d  train %.6f  val_mse %.6f  lr %.2e' % (epoch, total / max(nb, 1), val, opt.param_groups[0]['lr']), flush=True)
        if val < best:
            best = val; best_epoch = epoch; wait = 0
            best_state = ({k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
                          {k: v.detach().cpu().clone() for k, v in dec.state_dict().items()})
        else:
            wait += 1
            if wait >= args.patience:
                print('early stop'); break
    if best_state is not None:
        enc.load_state_dict(best_state[0]); dec.load_state_dict(best_state[1])
    print('best epoch', best_epoch, 'val_mse', best)
    outpath = os.path.join(ROOT, f'models/l1_b{args.b}.pt')
    torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict(), b=args.b, val_mse=best, epoch=best_epoch), outpath)
    bpp, ssims, rec = evaluate(enc, dec, xte, args.b, device)
    i = args.b - 1
    base_path = os.path.join(ROOT, 'results/results_final.json')
    base_bpp = base_ssim = None
    if os.path.exists(base_path):
        base = json.load(open(base_path))
        summary = base.get('summary', {})
        base_bpp = summary.get('bpp_baseline', [None] * 4)[i]
        base_ssim = summary.get('ssim_baseline', [None] * 4)[i]
    if base_bpp is not None:
        print('AFTER: bpp=%.4f SSIM=%.4f | baseline bpp=%.4f SSIM=%.4f | dSSIM=%+.4f'
              % (bpp.mean(), ssims.mean(), base_bpp, base_ssim,
                 ssims.mean() - base_ssim))
    else:
        print('AFTER: bpp=%.4f SSIM=%.4f (baseline summary not found)' % (bpp.mean(), ssims.mean()))
    json.dump(dict(b=args.b, bpp=[float(x) for x in bpp], ssim=[float(x) for x in ssims],
                   mean_bpp=float(bpp.mean()), mean_ssim=float(ssims.mean()), epoch=best_epoch),
              open(os.path.join(ROOT, f'experiments/l1_b{args.b}.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
