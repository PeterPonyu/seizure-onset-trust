"""Verify the headline metrics of the study directly from the released Figshare data archive."""
import csv
import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr

from .fusion import auroc, compute_patient_trust, fuse_scores, within_hospital_spearman
from .models import load_checkpoint


def _read_csv(path: Path) -> List[Dict[str, str]]:
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def verify_release(data_dir: str | Path) -> Dict[str, float]:
    """Recompute core metrics from unpacked patient_maps, source_data, and trained_networks."""
    base = Path(data_dir)
    main_patients = _read_csv(base / 'patient_maps' / 'patients_main_362.csv')
    held_patients = _read_csv(base / 'patient_maps' / 'patients_heldout_41.csv')

    eight = [r for r in main_patients if r['hospital'] != 'Temporal sets']
    assert len(eight) == 349, f'Expected 349 eight-hospital patients, found {len(eight)}'
    assert len(held_patients) == 41, f'Expected 41 held-out patients, found {len(held_patients)}'

    auroc_f = np.array([float(r['auroc_fused']) for r in eight])
    auroc_n = np.array([float(r['auroc_networks']) for r in eight])
    auroc_s = np.array([float(r['auroc_spikes']) for r in eight])
    trust = np.array([float(r['trust_score']) for r in eight])
    hosps = np.array([r['hospital'] for r in eight])

    # Within-hospital rank thirds matching the paper's 0.71 / 0.80 / 0.88 summary.
    from .fusion import hospital_rank
    t_rank = hospital_rank(trust, hosps)
    thirds = np.digitize(t_rank, [-1.0 / 6.0, 1.0 / 6.0])
    tier_means = [float(auroc_f[thirds == c].mean()) for c in range(3)]
    trust_rho = within_hospital_spearman(trust, auroc_f, hosps)

    # Recompute held-out 41 patients from contact-level maps using frozen constants.
    held_contacts = _read_csv(base / 'patient_maps' / 'contacts_heldout_41.csv.gz')
    by_sub: Dict[str, List[Dict[str, str]]] = {}
    for row in held_contacts:
        by_sub.setdefault(row['subject_id'], []).append(row)
    held_aucs, held_trusts = [], []
    for row in held_patients:
        sub = row['subject_id']
        rows = by_sub[sub]
        y = np.array([int(c['soz']) == 1 for c in rows])
        net = np.array([float(c['net_score']) for c in rows])
        spk = np.array([float(c['log_spike_rate']) for c in rows])
        names = [c['contact_name'] for c in rows]
        xyz = np.array([[float(c['x']), float(c['y']), float(c['z'])] for c in rows])
        f = fuse_scores(net, spk, names)
        res = compute_patient_trust(f, net, spk, xyz)
        held_aucs.append(auroc(y, f))
        held_trusts.append(float(res['trust']))
    held_rho, held_p = spearmanr(held_trusts, held_aucs)

    # Verify trained checkpoint loading if present.
    ckpt_dir = base / 'trained_networks'
    loaded_ckpts = 0
    if ckpt_dir.exists():
        for pt in sorted(ckpt_dir.glob('*.pt')):
            load_checkpoint(pt, device='cpu')
            loaded_ckpts += 1

    summary = {
        'n_eight_hospitals': len(eight),
        'mean_auroc_fused': float(auroc_f.mean()),
        'mean_auroc_networks': float(auroc_n.mean()),
        'mean_auroc_spikes': float(auroc_s.mean()),
        'trust_rho_eight_hospitals': trust_rho,
        'trust_tier_low_auroc': tier_means[0],
        'trust_tier_mid_auroc': tier_means[1],
        'trust_tier_high_auroc': tier_means[2],
        'n_heldout': len(held_patients),
        'heldout_trust_rho': float(held_rho),
        'heldout_trust_p': float(held_p),
        'loaded_checkpoints': loaded_ckpts,
    }
    return summary
