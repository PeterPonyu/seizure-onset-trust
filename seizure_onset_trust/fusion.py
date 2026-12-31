"""Late fusion of interictal neural scores and spike rates, and label-free patient-level trust."""
import re
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

# Frozen calibration constants learned on seven hospitals (used without change on the 41 held-out patients).
FROZEN_FUSE = (0.25, 1.0, 0.35)
FROZEN_MEAN = {
    'height': 1.9407188407410019,
    'compact': 0.6067103594989907,
    'agree': 0.6083582191673602,
}
FROZEN_SD = {
    'height': 0.26132410067626705,
    'compact': 0.38231631500975316,
    'agree': 0.25307289212894524,
}
FROZEN_CUTS = (-0.3012245139592773, 0.42015163205699363)


def zscore(values: np.ndarray) -> np.ndarray:
    """Within-patient z-score normalization."""
    v = np.asarray(values, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def parse_contact_names(names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Split each contact label into electrode shaft identifier and integer contact index."""
    electrodes, indices = [], []
    for raw in names:
        clean = re.sub(r'[\s_]+', '', str(raw)).upper()
        m = re.match(r'^(.*?)0*(\d+)(\D*)$', clean)
        if m:
            electrodes.append(m.group(1) + m.group(3))
            indices.append(int(m.group(2)))
        else:
            electrodes.append(str(raw))
            indices.append(0)
    return np.array(electrodes, dtype=object), np.array(indices, dtype=int)


def electrode_distance_matrix(names: Sequence[str]) -> np.ndarray:
    """Compute intra-electrode index distance matrix (1e6 across distinct shafts)."""
    elec, idx = parse_contact_names(names)
    d = np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    d[elec[:, None] != elec[None, :]] = 1e6
    return d


def fuse_scores(
    net_scores: np.ndarray,
    spike_scores: np.ndarray,
    contact_names: Sequence[str],
    spike_weight: float = FROZEN_FUSE[0],
    smooth_width: float = FROZEN_FUSE[1],
    smooth_alpha: float = FROZEN_FUSE[2],
) -> np.ndarray:
    """Combine neural-network and log-spike contact scores with along-electrode smoothing."""
    x = zscore(net_scores) + spike_weight * zscore(spike_scores)
    d = electrode_distance_matrix(contact_names)
    W = np.exp(-0.5 * (d / smooth_width) ** 2)
    np.fill_diagonal(W, 0.0)
    s = W.sum(axis=1)
    smoothed = np.where(s > 1e-6, (W @ x) / np.maximum(s, 1e-9), x)
    return (1.0 - smooth_alpha) * x + smooth_alpha * smoothed


def _top_indices(values: np.ndarray) -> np.ndarray:
    k = max(4, round(0.1 * len(values)))
    return np.argsort(-values, kind='stable')[:k]


def height_sign(map_scores: np.ndarray) -> float:
    """Peak prominence (height) of the top 10% contacts relative to patient mean and std."""
    v = np.asarray(map_scores, dtype=np.float64)
    return float((v[_top_indices(v)].mean() - v.mean()) / (v.std() + 1e-12))


def compactness_sign(map_scores: np.ndarray, xyz: Optional[np.ndarray], n_perm: int = 200, seed: int = 0) -> float:
    """Spatial compactness of top-ranked contacts relative to random draws on the same implant.

    Returns NaN when 3D contact coordinates are unavailable.
    """
    if xyz is None:
        return float('nan')
    p = np.asarray(xyz, dtype=np.float64)
    v = np.asarray(map_scores, dtype=np.float64)
    ok = np.isfinite(p).all(axis=1)
    if ok.sum() < 10:
        return float('nan')
    v, p = v[ok], p[ok]
    D = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
    rng = np.random.default_rng(seed)
    k = max(4, round(0.1 * len(v)))
    tri = np.triu_indices(k, 1)

    def _mean_dist(idx: np.ndarray) -> float:
        return float(D[np.ix_(idx, idx)][tri].mean())

    top_dist = _mean_dist(_top_indices(v))
    null_dist = np.mean([_mean_dist(rng.permutation(len(v))[:k]) for _ in range(n_perm)])
    return float(-np.log(top_dist / null_dist))


def agreement_sign(net_scores: np.ndarray, spike_scores: np.ndarray) -> float:
    """Pearson correlation between z-scored neural-network and spike maps within one patient."""
    return float(np.corrcoef(zscore(net_scores), zscore(spike_scores))[0, 1])


def compute_patient_trust(
    fused_scores: np.ndarray,
    net_scores: np.ndarray,
    spike_scores: np.ndarray,
    xyz: Optional[np.ndarray] = None,
    mean: Mapping[str, float] = FROZEN_MEAN,
    sd: Mapping[str, float] = FROZEN_SD,
    cuts: Tuple[float, float] = FROZEN_CUTS,
) -> Dict[str, float | int]:
    """Compute the three label-free trust signs, composite trust score, and trust tier (0, 1, 2)."""
    signs = {
        'height': height_sign(fused_scores),
        'compact': compactness_sign(fused_scores, xyz),
        'agree': agreement_sign(net_scores, spike_scores),
    }
    standardized = [(signs[k] - mean[k]) / sd[k] for k in ('height', 'compact', 'agree')]
    trust_val = float(np.nanmean(standardized))
    tier = int(np.digitize(trust_val, cuts))
    return {
        **signs,
        'trust': trust_val,
        'tier': tier,
    }


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware area under the ROC curve."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(y_score, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(p, kind='mergesort')
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    uniq, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    if len(uniq) < len(p):
        sums = np.zeros(len(uniq), dtype=np.float64)
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def hospital_rank(values: np.ndarray, hospitals: np.ndarray) -> np.ndarray:
    """Within-hospital fractional ranks centered in [-0.5, 0.5]."""
    v = np.asarray(values, dtype=np.float64)
    h = np.asarray(hospitals)
    out = np.full(len(v), np.nan, dtype=np.float64)
    for u in np.unique(h):
        mask = (h == u) & np.isfinite(v)
        if mask.any():
            out[mask] = (rankdata(v[mask]) - 0.5) / mask.sum() - 0.5
    return out


def within_hospital_spearman(x: np.ndarray, y: np.ndarray, hospitals: np.ndarray) -> float:
    """Pooled correlation of within-hospital ranks."""
    mask = np.isfinite(x) & np.isfinite(y)
    rx = hospital_rank(np.where(mask, x, np.nan), hospitals)[mask]
    ry = hospital_rank(np.where(mask, y, np.nan), hospitals)[mask]
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 0) -> Tuple[float, float, float]:
    """Return (mean, 2.5th percentile, 97.5th percentile) via nonparametric bootstrap."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(v), size=(n_boot, len(v)))
    lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)
