"""Command-line entry point for seizure-onset-trust."""
import argparse
import json

import numpy as np
import torch

from .fusion import auroc, compute_patient_trust, fuse_scores
from .models import Net
from .verify import verify_release


def run_demo() -> None:
    rng = np.random.default_rng(0)
    n_contacts = 64
    names = [f'LA{i + 1}' for i in range(16)] + [f'LH{i + 1}' for i in range(16)] + [
        f'RA{i + 1}' for i in range(16)
    ] + [f'RH{i + 1}' for i in range(16)]
    xyz = np.zeros((n_contacts, 3), dtype=np.float64)
    for s in range(4):
        for i in range(16):
            xyz[s * 16 + i] = [(-30 if s < 2 else 30) + i * 3.5, -10 + (s % 2) * 20, -15 + i * 0.5]
    soz = np.zeros(n_contacts, dtype=bool)
    soz[:6] = True
    net_scores = rng.normal(0.0, 1.0, n_contacts) + 2.2 * soz
    spike_scores = rng.normal(0.0, 1.0, n_contacts) + 1.8 * soz
    fused = fuse_scores(net_scores, spike_scores, names)
    trust = compute_patient_trust(fused, net_scores, spike_scores, xyz)

    cfg = dict(
        arch='convT',
        d=64,
        depth=2,
        ctx='none',
        win=20,
        drop=0.1,
        wave=1,
        env=1,
        scale=1,
        pos=0,
        patch=100,
    )
    model = Net(cfg, 1).eval()
    with torch.no_grad():
        out = model(
            torch.zeros(4, 4000),
            torch.zeros(4, 3, 400),
            torch.zeros(4, 4),
            torch.zeros(4, 10),
        )
    print(
        json.dumps(
            {
                'demo_auroc_networks': round(auroc(soz, net_scores), 3),
                'demo_auroc_spikes': round(auroc(soz, spike_scores), 3),
                'demo_auroc_fused': round(auroc(soz, fused), 3),
                'trust_signs': {k: round(float(v), 3) for k, v in trust.items() if k != 'tier'},
                'trust_tier': int(trust['tier']),
                'convT_output_shape': list(out.shape),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog='seizure-onset-trust',
        description='Late fusion and patient-level reliability scoring for seizure onset zone maps.',
    )
    sub = parser.add_subparsers(dest='cmd')
    sub.add_parser('demo', help='Run a self-contained synthetic patient fusion and model smoke test.')
    p_ver = sub.add_parser('verify', help='Recompute headline metrics from an unpacked Figshare data directory.')
    p_ver.add_argument('data_dir', help='Directory containing patient_maps/, source_data/, and trained_networks/.')
    args = parser.parse_args()
    if args.cmd == 'verify':
        print(json.dumps(verify_release(args.data_dir), indent=2))
    else:
        run_demo()


if __name__ == '__main__':
    main()
