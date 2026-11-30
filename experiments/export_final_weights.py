"""Export PyTorch L1 weights to a role-keyed .npz for Keras import."""
import os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONV_ENC = ['conv1', 'res1.c1', 'res1.c2', 'res2.c1', 'res2.c2', 'res2.skip',
            'res3.c1', 'res3.c2', 'res3.skip']
BN_ENC = ['bn1', 'res1.b1', 'res1.b2', 'res2.b1', 'res2.b2', 'res2.skip_bn',
          'res3.b1', 'res3.b2', 'res3.skip_bn']
CONV_DEC = ['conv1', 'conv2', 'conv3', 'out']
BN_DEC = ['bn1', 'bn2', 'bn3']

for b in [1, 2, 3, 4]:
    l1_path = os.path.join(ROOT, f'models/l1_b{b}.pt')
    if not os.path.exists(l1_path):
        raise FileNotFoundError('Missing %s; run experiments/finetune_l1.py --b %d first' % (l1_path, b))
    ck = torch.load(l1_path, map_location='cpu')
    out = {}
    for prefix, sd, convs, bns in [('enc', ck['enc'], CONV_ENC, BN_ENC),
                                   ('dec', ck['dec'], CONV_DEC, BN_DEC)]:
        for i, name in enumerate(convs):
            out[f'{prefix}_conv_{i}_k'] = np.transpose(sd[name + '.weight'].numpy(), (2, 3, 1, 0))
            out[f'{prefix}_conv_{i}_b'] = sd[name + '.bias'].numpy()
        for i, name in enumerate(bns):
            out[f'{prefix}_bn_{i}_g'] = sd[name + '.weight'].numpy()
            out[f'{prefix}_bn_{i}_b'] = sd[name + '.bias'].numpy()
            out[f'{prefix}_bn_{i}_m'] = sd[name + '.running_mean'].numpy()
            out[f'{prefix}_bn_{i}_v'] = sd[name + '.running_var'].numpy()
    path = os.path.join(ROOT, f'models/final_export_b{b}.npz')
    np.savez(path, **out)
    print('b=%d -> %s' % (b, path))
