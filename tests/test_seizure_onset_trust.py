"""Unit tests for seizure-onset-trust."""
import numpy as np
import torch

from seizure_onset_trust import (
    Net,
    agreement_sign,
    auroc,
    compactness_sign,
    compute_patient_trust,
    electrode_distance_matrix,
    fuse_scores,
    height_sign,
    parse_contact_names,
    within_hospital_spearman,
)


def test_parse_contact_names_and_distances():
    elec, idx = parse_contact_names(['LA01', 'LA02', 'LA10', 'RH1', 'RH2'])
    assert list(elec) == ['LA', 'LA', 'LA', 'RH', 'RH']
    assert list(idx) == [1, 2, 10, 1, 2]
    d = electrode_distance_matrix(['LA01', 'LA02', 'RH1'])
    assert d[0, 1] == 1.0
    assert d[0, 2] == 1e6


def test_auroc_exact_and_ties():
    y = np.array([1, 1, 0, 0], dtype=bool)
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_fusion_and_trust_order():
    rng = np.random.default_rng(7)
    names = [f'E{i // 8}_{i % 8 + 1}' for i in range(48)]
    xyz = np.array([[i // 8 * 20.0, (i % 8) * 4.0, 0.0] for i in range(48)])
    soz = np.zeros(48, dtype=bool)
    soz[:5] = True

    net_good = rng.normal(0.0, 0.5, 48) + 3.0 * soz
    spk_good = rng.normal(0.0, 0.5, 48) + 2.5 * soz
    f_good = fuse_scores(net_good, spk_good, names)
    t_good = compute_patient_trust(f_good, net_good, spk_good, xyz)

    net_bad = rng.normal(0.0, 1.0, 48)
    spk_bad = rng.normal(0.0, 1.0, 48)
    f_bad = fuse_scores(net_bad, spk_bad, names)
    t_bad = compute_patient_trust(f_bad, net_bad, spk_bad, xyz)

    assert auroc(soz, f_good) > 0.95
    assert t_good['trust'] > t_bad['trust']
    assert height_sign(f_good) > 0.0
    assert compactness_sign(f_good, xyz) > compactness_sign(f_bad, xyz)
    assert agreement_sign(net_good, spk_good) > agreement_sign(net_bad, spk_bad)


def test_trust_works_without_coordinates():
    rng = np.random.default_rng(11)
    names = [f'A{i + 1}' for i in range(30)]
    net = rng.normal(size=30)
    spk = net + rng.normal(scale=0.3, size=30)
    fused = fuse_scores(net, spk, names)
    res = compute_patient_trust(fused, net, spk, xyz=None)
    assert np.isnan(res['compact'])
    assert np.isfinite(res['trust'])
    assert res['tier'] in (0, 1, 2)


def test_within_hospital_spearman():
    x = np.array([1, 2, 3, 4, 10, 20, 30, 40], dtype=float)
    y = np.array([2, 4, 6, 8, 1, 2, 3, 4], dtype=float)
    h = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert abs(within_hospital_spearman(x, y, h) - 1.0) < 1e-12


def test_convt_and_resnet_forward():
    for arch in ('convT', 'resnet'):
        cfg = dict(
            arch=arch,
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
        net = Net(cfg, 1).eval()
        with torch.no_grad():
            y = net(torch.zeros(3, 4000), torch.zeros(3, 3, 400), torch.zeros(3, 4), torch.zeros(3, 10))
        assert tuple(y.shape) == (3, 1)
