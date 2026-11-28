"""Axis 2 (time constant) and axis 1 (latent != volatility), measured.

No strategy return is computed anywhere in this file. Only: prices, latent
state variables, their transition counts, and their correlation with volatility.
"""
from __future__ import annotations
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from pathlib import Path

ROOT = _REPO
PANEL = ROOT / "data/cache/trend_universe_m1.parquet"

px = pd.read_parquet(PANEL)
print(f"panel {PANEL.name}: {px.shape[0]} sessions x {px.shape[1]} instruments, "
      f"{px.index.min().date()} -> {px.index.max().date()}")

lp = np.log(px)
dlp = lp.diff()

# ---------- N>=30 sample, same rule as the locked prespec (252d of history) ----------
have252 = px.notna().rolling(252).sum().ge(252).sum(axis=1)
start = have252[have252 >= 30].index[0]
print(f"first session with N>=30 instruments having 252d history: {start.date()}")
sub = slice(start, None)
years = (px.index[-1] - start).days / 365.25
print(f"active sample: {px.loc[sub].shape[0]} sessions, {years:.1f} years")

# ---------- L1: trend-vs-chop, directional efficiency ----------
W = 63
num = (lp - lp.shift(W)).abs()
den = dlp.abs().rolling(W).sum()
ER = (num / den.replace(0.0, np.nan))          # per instrument, in [0,1]
er_book = ER.median(axis=1).rename("ER63")     # cross-sectional median

# ---------- volatility, the thing we must NOT be ----------
vol_i = dlp.rolling(W).std() * np.sqrt(252)
vol_book = vol_i.median(axis=1).rename("VOL63")

# ---------- L2: correlation structure ----------
# fixed complete block: instruments with data on every session from `start`
full = px.loc[sub].columns[px.loc[sub].notna().all()]
print(f"complete block from {start.date()}: {len(full)} instruments -> {list(full)}")
R = dlp.loc[sub, full]
def rolling_corr_stats(R, w=63):
    idx, mc, ev1 = [], [], []
    V = R.to_numpy(float)
    n, k = V.shape
    for e in range(w, n + 1):
        b = V[e - w:e]
        if np.isnan(b).any():
            continue
        C = np.corrcoef(b, rowvar=False)
        iu = np.triu_indices(k, 1)
        idx.append(R.index[e - 1]); mc.append(float(C[iu].mean()))
        ev = np.linalg.eigvalsh(C)[::-1]
        ev1.append(float(ev[0] / ev.sum()))
    return pd.DataFrame({"mean_corr": mc, "eig1_share": ev1}, index=pd.DatetimeIndex(idx))
cs = rolling_corr_stats(R, 63)
print(f"correlation stats: {len(cs)} sessions, mean_corr mean={cs['mean_corr'].mean():.3f} "
      f"min={cs['mean_corr'].min():.3f} max={cs['mean_corr'].max():.3f}")

# ---------- axis 1: is the latent volatility in disguise? ----------
def rel(a, b, name):
    j = pd.concat([a, b], axis=1).dropna()
    p = j.iloc[:, 0].corr(j.iloc[:, 1]); s = j.iloc[:, 0].corr(j.iloc[:, 1], method="spearman")
    print(f"  corr({name}, VOL63): pearson {p:+.3f}  spearman {s:+.3f}  n={len(j)}")
    return p, s
print("AXIS 1 — correlation of each candidate latent with realised volatility:")
rel(er_book.loc[sub], vol_book.loc[sub], "ER63 book-median")
rel(cs["mean_corr"], vol_book.loc[sub], "mean pairwise corr")
rel(cs["eig1_share"], vol_book.loc[sub], "first eigenvalue share")

# ---------- detectors ----------
def expanding_median_state(x: pd.Series, min_periods=756) -> pd.Series:
    """Two-state split on an expanding median. Parameter-free, causal."""
    q = x.expanding(min_periods=min_periods).rank(pct=True)
    return (q > 0.5).astype(float).where(q.notna())

def count_transitions(s: pd.Series, label: str):
    c = s.dropna()
    if len(c) < 2:
        print(f"  {label}: empty"); return
    tr = int((c.diff().fillna(0) != 0).sum())
    yr = (c.index[-1] - c.index[0]).days / 365.25
    print(f"  {label}: n={len(c)} transitions={tr} years={yr:.1f} per_year={tr/yr:.2f} "
          f"mean_duration={len(c)/max(tr,1):.0f} sessions")
    return tr / yr

def bocpd(x: np.ndarray, hazard: float, mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0, trunc=600):
    """Adams & MacKay (2007), Normal-inverse-gamma conjugate. Returns MAP run length."""
    n = len(x)
    R = np.zeros(trunc + 1); R[0] = 1.0
    mu = np.array([mu0]); kap = np.array([kappa0]); al = np.array([alpha0]); be = np.array([beta0])
    maprl = np.zeros(n, dtype=int)
    from scipy import stats as st
    for t in range(n):
        df = 2 * al
        scale = np.sqrt(be * (kap + 1) / (al * kap))
        pred = st.t.pdf((x[t] - mu) / scale, df) / scale
        m = len(pred)
        growth = R[:m] * pred * (1 - hazard)
        cp = (R[:m] * pred * hazard).sum()
        newR = np.zeros(trunc + 1)
        newR[1:min(m + 1, trunc + 1)] = growth[:min(m, trunc)]
        newR[0] = cp
        s = newR.sum()
        R = newR / s if s > 0 else newR
        # update sufficient statistics
        mu_n = np.concatenate([[mu0], (kap * mu + x[t]) / (kap + 1)])
        kap_n = np.concatenate([[kappa0], kap + 1])
        al_n = np.concatenate([[alpha0], al + 0.5])
        be_n = np.concatenate([[beta0], be + kap * (x[t] - mu) ** 2 / (2 * (kap + 1))])
        keep = min(len(mu_n), trunc + 1)
        mu, kap, al, be = mu_n[:keep], kap_n[:keep], al_n[:keep], be_n[:keep]
        maprl[t] = int(np.argmax(R))
    return maprl

def bocpd_changepoints(x: pd.Series, hazard: float, label: str):
    v = x.dropna()
    z = ((v - v.expanding(252).mean()) / v.expanding(252).std()).dropna()
    maprl = bocpd(z.to_numpy(float), hazard)
    # a changepoint: MAP run length drops (reset), counted once per drop
    drops = np.r_[False, np.diff(maprl) < 0]
    n_cp = int(drops.sum())
    yr = (z.index[-1] - z.index[0]).days / 365.25
    print(f"  {label} (hazard 1/{int(1/hazard)}): changepoints={n_cp} years={yr:.1f} "
          f"per_year={n_cp/yr:.2f}")
    return n_cp / yr

def cusum_changepoints(x: pd.Series, k: float, h: float, label: str):
    """Two-sided Page CUSUM on the standardised latent; reset at each alarm."""
    v = x.dropna()
    z = ((v - v.expanding(252).mean()) / v.expanding(252).std()).dropna()
    gp = gm = 0.0; n_cp = 0
    for val in z.to_numpy(float):
        gp = max(0.0, gp + val - k); gm = max(0.0, gm - val - k)
        if gp > h or gm > h:
            n_cp += 1; gp = gm = 0.0
    yr = (z.index[-1] - z.index[0]).days / 365.25
    print(f"  {label} (k={k}, h={h}): alarms={n_cp} years={yr:.1f} per_year={n_cp/yr:.2f}")
    return n_cp / yr

print("\nAXIS 2 — transitions per year. Reference: A' sparse jump = 0.53/yr (13 in 24.4y).")
print(" [a] two-state expanding-median split (same shape as the programme's control)")
count_transitions(expanding_median_state(er_book.loc[sub]), "ER63 book-median, 2-state")
count_transitions(expanding_median_state(cs["mean_corr"]), "mean pairwise corr, 2-state")
count_transitions(expanding_median_state(cs["eig1_share"]), "eig1 share, 2-state")

print(" [b] Bayesian online change-point detection (Adams & MacKay 2007)")
for hz in (1/250, 1/60):
    bocpd_changepoints(er_book.loc[sub], hz, "ER63 book-median")
for hz in (1/250, 1/60):
    bocpd_changepoints(cs["mean_corr"], hz, "mean pairwise corr")

print(" [c] Page CUSUM, two-sided, reset at alarm")
for k, h in ((0.5, 5.0), (0.5, 10.0), (1.0, 5.0)):
    cusum_changepoints(er_book.loc[sub], k, h, "ER63 book-median")
for k, h in ((0.5, 5.0), (0.5, 10.0)):
    cusum_changepoints(cs["mean_corr"], k, h, "mean pairwise corr")

# ---------- how wide is the object the switch could act on ----------
def tsmom_sign(p, lb, sk):
    return np.sign(p.shift(sk) / p.shift(lb) - 1.0)
slow = tsmom_sign(px, 252, 21)
for lb, sk in ((63, 5), (42, 1), (21, 1), (126, 10)):
    fast = tsmom_sign(px, lb, sk)
    both = (slow.notna() & fast.notna())
    agree = ((slow == fast) & both).sum().sum() / both.sum().sum()
    print(f"signal agreement sign(12-1) vs sign({lb}-{sk}): {agree:.3f} "
          f"-> disagreement {1-agree:.3f} of instrument-sessions")
