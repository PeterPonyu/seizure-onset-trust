"""Neural architectures for interictal intracranial EEG seizure onset zone scoring."""
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 200
FE = 20


class Att(nn.Module):
    """Multi-head self-attention block with pre-norm and GELU feed-forward layer."""

    def __init__(self, d: int, p: float, h: int = 4):
        super().__init__()
        self.h = h
        self.q = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.f = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(2 * d, d),
        )
        self.p = nn.Dropout(p)

    def forward(self, x: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, C = x.shape
        q, k, v = self.q(self.n1(x)).view(B, L, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        mask = None if m is None else m[:, None, None]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.p(self.o(attn.transpose(1, 2).reshape(B, L, C)))
        return x + self.p(self.f(self.n2(x)))


def log_spectrum(w: torch.Tensor) -> torch.Tensor:
    """Compute 45-bin log power spectrum (1-90 Hz) over 2-second sliding windows."""
    x = w.unfold(-1, 400, 200)
    x = x - x.mean(-1, keepdim=True)
    win = torch.hann_window(400, device=w.device, dtype=x.dtype)
    f = torch.fft.rfft(x * win, dim=-1).abs() ** 2
    return torch.log10(f.float() + 1e-3)[..., 2:182].unflatten(-1, (45, 4)).mean(-1)


class Enc(nn.Module):
    """Single-contact interictal iEEG waveform and envelope encoder."""

    def __init__(self, c: Dict[str, Any]):
        super().__init__()
        self.c = c
        d, p, a = c['d'], c['drop'], c['arch']
        P = c['patch']
        self.P = P
        if a in ('linear', 'mlp'):
            k = 45 + 9
            self.bn = nn.BatchNorm1d(k)
            if a == 'linear':
                self.net = nn.Linear(k, d)
            else:
                self.net = nn.Sequential(
                    nn.Linear(k, 4 * d),
                    nn.GELU(),
                    nn.Dropout(p),
                    nn.Linear(4 * d, 4 * d),
                    nn.GELU(),
                    nn.Dropout(p),
                    nn.Linear(4 * d, d),
                )
        elif a in ('patch', 'mixer', 'gru', 'bag'):
            self.inp = nn.Linear(P + 3 * (P // 10), d)
        elif a == 'specT':
            self.inp = nn.Linear(45 + 3, d)
        elif a in ('cnn', 'convT', 'tcn', 'resnet'):
            ch = [d // 2, d, d]
            st = [4, 5, 5]
            self.stem = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(i, o, k, t, k // 2),
                        nn.GroupNorm(4, o),
                        nn.GELU(),
                    )
                    for i, o, k, t in zip([1] + ch[:-1], ch, [25, 15, 9], st)
                ]
            )
            self.ev = nn.Conv1d(3, d, 11, 10, 5)
        if a in ('patch', 'specT', 'convT'):
            self.bl = nn.ModuleList([Att(d, p) for _ in range(c['depth'])])
        if a == 'cnn':
            self.bl = nn.ModuleList(
                [
                    nn.Sequential(nn.Conv1d(d, d, 5, 1, 2), nn.GroupNorm(4, d), nn.GELU(), nn.Dropout(p))
                    for _ in range(c['depth'])
                ]
            )
        if a in ('resnet', 'tcn'):
            self.bl = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.GroupNorm(4, d),
                        nn.GELU(),
                        nn.Conv1d(
                            d,
                            d,
                            5,
                            1,
                            2 * (2 ** (i % 5) if a == 'tcn' else 1),
                            dilation=2 ** (i % 5) if a == 'tcn' else 1,
                        ),
                        nn.GELU(),
                        nn.Dropout(p),
                        nn.Conv1d(d, d, 1),
                    )
                    for i in range(c['depth'])
                ]
            )
        if a == 'mixer':
            L = int(c['win'] * FS) // P
            self.bl = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.LayerNorm(d),
                            nn.Sequential(nn.Linear(L, L), nn.GELU(), nn.Linear(L, L)),
                            nn.LayerNorm(d),
                            nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d)),
                        ]
                    )
                    for _ in range(c['depth'])
                ]
            )
        if a == 'gru':
            self.bl = nn.GRU(d, d, c['depth'], batch_first=True)
        self.mask = nn.Parameter(torch.zeros(d))
        self.sc = nn.Linear(4, d)
        self.norm = nn.LayerNorm(d)
        L = 400
        t = torch.arange(L)[:, None]
        k = torch.exp(-torch.arange(0, d, 2) * math.log(1e4) / d)
        pe = torch.zeros(L, d)
        pe[:, 0::2] = torch.sin(t * k)
        pe[:, 1::2] = torch.cos(t * k)
        self.register_buffer('pe', pe * 0.1)

    def tokens(self, w: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        B = len(w)
        P = self.P
        return torch.cat(
            [w.view(B, -1, P), e.unfold(2, P // 10, P // 10).permute(0, 2, 1, 3).reshape(B, -1, 3 * (P // 10))],
            2,
        )

    def body(self, h: torch.Tensor) -> torch.Tensor:
        a = self.c['arch']
        if a == 'mixer':
            for n1, t, n2, f in self.bl:
                h = h + t(n1(h).transpose(1, 2)).transpose(1, 2)
                h = h + f(n2(h))
        elif a == 'gru':
            h = self.bl(h)[0]
        elif a == 'bag':
            h = F.gelu(h)
        else:
            for b in self.bl:
                h = b(h)
        return h

    def forward(
        self,
        w: torch.Tensor,
        e: torch.Tensor,
        x: torch.Tensor,
        mk: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a = self.c['arch']
        if a in ('linear', 'mlp'):
            z = torch.cat([log_spectrum(w).mean(1) * self.c['wave'], e.mean(2), e.std(2), e.amax(2) / 3], 1)
            h = self.net(self.bn(z))
        elif a in ('patch', 'mixer', 'gru', 'bag'):
            h = self.inp(self.tokens(w, e))
            if mk is not None:
                h = torch.where(mk[..., None], self.mask, h)
            h = self.body(h + self.pe[: h.shape[1]])
            if mk is not None:
                return h
            h = h.mean(1)
        elif a == 'specT':
            q = log_spectrum(w) * self.c['wave']
            ee = e.unfold(2, 40, 20).mean(-1).transpose(1, 2)
            h = self.body(self.inp(torch.cat([q, ee], 2)) + self.pe[: q.shape[1]]).mean(1)
        else:
            h = w[:, None]
            for b in self.stem:
                h = b(h)
            h = h + self.ev(e).repeat_interleave(max(1, h.shape[2] // (e.shape[2] // 10)), 2)[:, :, : h.shape[2]]
            if a == 'convT':
                h = self.body(h.transpose(1, 2) + self.pe[: h.shape[2]]).mean(1)
            elif a == 'cnn':
                h = self.body(h).mean(2)
            else:
                for b in self.bl:
                    h = h + b(h)
                h = h.mean(2)
        return self.norm(h + self.sc(x))


class Net(nn.Module):
    """Contact-level seizure onset zone scorer."""

    def __init__(self, c: Dict[str, Any], k: int = 1):
        super().__init__()
        self.c = c
        d = c['d']
        self.enc = Enc(c)
        self.pos = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        x = c['ctx']
        if x == 'attn':
            self.ctx = nn.ModuleList([Att(d, c['drop']) for _ in range(2)])
        self.out = nn.Linear(d * (2 if x == 'rel' else 1), k)

    def head(self, h: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.c['ctx']
        if x == 'attn':
            for b in self.ctx:
                h = b(h, m)
        if x == 'rel':
            mm = m[..., None].float()
            u = (h * mm).sum(1, keepdim=True) / mm.sum(1, keepdim=True)
            h = torch.cat([h - u, u.expand_as(h)], 2)
        return self.out(h)

    def forward(
        self,
        w: torch.Tensor,
        e: torch.Tensor,
        x: torch.Tensor,
        g: torch.Tensor,
        m: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.enc(w, e, x)
        if self.c['pos']:
            h = h + self.pos(g)
        if m is not None:
            z = h.new_zeros(*m.shape, h.shape[1])
            z[m] = h
            return self.head(z, m)[m]
        return self.head(h)


def load_checkpoint(path: str | Path, device: str = 'cpu') -> Tuple[Net, Dict[str, Any]]:
    """Load one released leave-one-hospital-out checkpoint on CPU or GPU."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cfg = ckpt['arch_config']
    net = Net(cfg, ckpt.get('num_outputs', 1)).to(device)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    return net, ckpt


def predict_ensemble(
    wave: np.ndarray,
    env: np.ndarray,
    scale_features: np.ndarray,
    checkpoint_paths: Iterable[str | Path],
    good_mask: Optional[np.ndarray] = None,
    device: str = 'cpu',
) -> np.ndarray:
    """Score contacts with an ensemble of released checkpoints over 20-second windows.

    Parameters
    ----------
    wave : ndarray of shape (n_contacts, n_samples) at 200 Hz, scaled by 1/32 if int8
    env : ndarray of shape (n_contacts, 3, n_env_samples) at 20 Hz, scaled by 1/50 if int8
    scale_features : ndarray of shape (n_contacts, 4), [log10(scale+1e-3), e1, e2, e3]
    checkpoint_paths : iterable of paths to .pt checkpoint files
    good_mask : optional boolean array of shape (n_contacts,) for within-patient normalization
    device : 'cpu' or 'cuda'
    """
    paths = list(checkpoint_paths)
    if not paths:
        raise ValueError('checkpoint_paths must not be empty')
    n_contacts = wave.shape[0]
    sec = wave.shape[1] / FS
    good = np.ones(n_contacts, dtype=bool) if good_mask is None else np.asarray(good_mask, dtype=bool)
    w_t = torch.as_tensor(wave, dtype=torch.float32, device=device)
    e_t = torch.as_tensor(env, dtype=torch.float32, device=device)
    g_zero = torch.zeros((n_contacts, 10), dtype=torch.float32, device=device)
    scores = np.zeros(n_contacts, dtype=np.float64)

    for p in paths:
        net, ckpt = load_checkpoint(p, device=device)
        mean = np.asarray(ckpt['feature_mean'], dtype=np.float64)
        sd = np.asarray(ckpt['feature_sd'], dtype=np.float64)
        sc = np.clip(np.nan_to_num((scale_features - mean) / sd), -5.0, 5.0)
        sc_t = torch.as_tensor(sc, dtype=torch.float32, device=device)
        if good.sum() > 3:
            sc_t = (sc_t - sc_t[good].median(0).values) / (sc_t[good].std(0) + 0.1)
        win = ckpt['arch_config']['win']
        n_win = max(1, min(6, int(sec // win)))
        starts = np.linspace(0.0, max(0.0, sec - win), n_win)
        win_w = int(win * FS)
        win_e = int(win * FE)
        with torch.no_grad():
            for st in starts:
                a = int(st * FE)
                out = net(w_t[:, a * 10 : a * 10 + win_w], e_t[:, :, a : a + win_e], sc_t, g_zero)[:, 0]
                scores += out.detach().cpu().numpy() / (len(starts) * len(paths))
    return scores
