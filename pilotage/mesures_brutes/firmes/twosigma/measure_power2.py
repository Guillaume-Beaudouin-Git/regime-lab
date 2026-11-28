"""MDE under the pairing the protocol would actually use: a TILT, not a switch.

Still blinded (legs demeaned). Also sizes the panel statistic: how many
(signal x state) cells and how many independent episodes feed it.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd, sys
sys.path.insert(0,str(_REPO))
from regime_lab.analysis.power import minimum_detectable_sharpe_difference as mde
from sklearn.cluster import KMeans
R=f"{_REPO}/"
def wide(p):
    d=pd.read_parquet(R+p); return d.pivot_table(index="period",columns="series_id",values="value").sort_index()
ind=wide("data/raw/panels/industry_49.parquet")/100.0
def xsz(df):
    m=df.mean(axis=1); s=df.std(axis=1,ddof=0).replace(0,np.nan)
    return df.sub(m,axis=0).div(s,axis=0).clip(-3,3)
lr=np.log1p(ind.clip(lower=-0.95))
S={"MOM":xsz(lr.rolling(231).sum().shift(21)),"REV":xsz(-lr.rolling(21).sum()),
   "LTREV":xsz(-lr.rolling(1008).sum().shift(252)),"LOWVOL":xsz(-lr.rolling(63).std()),
   "SEAS":xsz(lr.rolling(252).sum().shift(252))}
idx=lr.index
W={k:v.shift(1).reindex(idx) for k,v in S.items()}
val=pd.concat([w.notna().all(axis=1) for w in W.values()],axis=1).all(axis=1); idx=idx[val]
Rt=ind.loc[idx].to_numpy()
Ws=np.stack([W[k].loc[idx].to_numpy() for k in S]); Ws=Ws/np.abs(Ws).sum(axis=2,keepdims=True)
legs=np.einsum('stn,tn->st',Ws,Rt)
eq=legs.mean(axis=0)
rng=np.random.default_rng(0)
def vt(x,t=0.10):
    s=pd.Series(x).rolling(63).std().shift(1)*np.sqrt(252)
    return x*np.clip(t/s.to_numpy(),0,3)
print("TILT pairing (weights 1/n -> 1/n*(1+d), d random, renormalised):")
for d in [0.25,0.50,1.00]:
    tl=np.repeat(rng.normal(0,d,size=(len(S),int(np.ceil(len(idx)/21)))),21,axis=1)[:,:len(idx)]
    w=np.clip(1.0/len(S)*(1+tl),0,None); w=w/w.sum(axis=0,keepdims=True)
    a=vt((legs*w).sum(axis=0)); b=vt(eq)
    m=~(np.isnan(a)|np.isnan(b)); a,b=a[m]-np.nanmean(a[m]),b[m]-np.nanmean(b[m])
    r=mde(a,b,mean_block=63,draws=2000,seed=0)
    print("   tilt sd %.2f : SE %.4f  MDE %.3f"%(d,r.se,r.mde))
print()
# panel statistic sizing
f=pd.read_parquet(R+"data/cache/features.parquet")
CTX=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63",
     "rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m",
     "xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63",
     "asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
X=f[CTX].dropna()
Z=((X-X.mean())/X.std(ddof=0))
lab=pd.Series(KMeans(4,n_init=20,random_state=0).fit_predict(Z.to_numpy()),index=X.index)
lab=lab.reindex(idx).ffill().dropna()
runs=(lab!=lab.shift()).cumsum()
ep=lab.groupby(runs).agg(state="first",n="size")
print("on the library's own sample %s -> %s (%.2f y):"%(idx.min().date(),idx.max().date(),(idx.max()-idx.min()).days/365.25))
print("   episodes %d | per state %s"%(len(ep),ep.groupby("state").size().to_dict()))
print("   median episode %d sessions, mean %.1f, p90 %.0f"%(ep.n.median(),ep.n.mean(),ep.n.quantile(.9)))
print("   sessions per state:",lab.value_counts().sort_index().to_dict())
nsig=11
print("   cells = %d signals x 4 states = %d ; min episodes per cell = %d"%(nsig,nsig*4,ep.groupby('state').size().min()))
