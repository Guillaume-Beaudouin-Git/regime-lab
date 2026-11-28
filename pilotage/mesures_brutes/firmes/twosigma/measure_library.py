"""How many GENUINELY independent signals can this programme assemble?

Measured in POSITION space only: each signal is a vector of cross-sectional
weights per day; two signals are "the same bet" when their weight vectors line
up. No forward return is ever multiplied in; no Sharpe, no PnL, nothing that
would tell me whether any of this earns anything.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
R=f"{_REPO}/"

def wide(path):
    d=pd.read_parquet(R+path)
    return d.pivot_table(index="period",columns="series_id",values="value").sort_index()

ind=wide("data/raw/panels/industry_49.parquet")/100.0
ff=wide("data/raw/panels/factors_5.parquet")/100.0
ind=ind.replace(-0.9999,np.nan)
print("industries",ind.shape,ind.index.min().date(),ind.index.max().date())

def xsz(df):
    """cross-sectional z-score, clipped, NaN->0"""
    m=df.mean(axis=1); s=df.std(axis=1,ddof=0).replace(0,np.nan)
    return df.sub(m,axis=0).div(s,axis=0).clip(-3,3)

lr=np.log1p(ind.clip(lower=-0.95))
def cum(a,b): return lr.rolling(a-b).sum().shift(b)   # t-a .. t-b
mkt=ff["ff_mkt-rf"]

sig={}
sig["IND_MOM_12_1"]=xsz(cum(252,21))
sig["IND_MOM_6_1"] =xsz(cum(126,21))
sig["IND_REV_1M"]  =xsz(-lr.rolling(21).sum())
sig["IND_REV_1W"]  =xsz(-lr.rolling(5).sum())
sig["IND_LTREV"]   =xsz(-cum(1260,252))
sig["IND_LOWVOL"]  =xsz(-lr.rolling(63).std())
sig["IND_VOLMOM"]  =xsz(-(lr.rolling(63).std()-lr.rolling(252).std()))
sig["IND_ACCEL"]   =xsz(lr.rolling(63).sum()-lr.rolling(252).sum())
sig["IND_SKEW"]    =xsz(-lr.rolling(63).skew())
# beta to market, 252d
cov=lr.rolling(252).cov(mkt.reindex(lr.index)); var=mkt.reindex(lr.index).rolling(252).var()
sig["IND_LOWBETA"] =xsz(-cov.div(var,axis=0))
# average pairwise correlation proxy: rolling corr of each industry with the equal-weight mean
ew=lr.mean(axis=1)
sig["IND_LOWCORR"] =xsz(-lr.rolling(126).corr(ew))
# seasonality: mean return in the same calendar month over the previous 10 years
mon=lr.groupby([lr.index.year,lr.index.month]).sum()
mon.index=pd.MultiIndex.from_tuples(mon.index,names=["y","m"])
seas=mon.groupby(level="m").apply(lambda g: g.shift(1).rolling(10,min_periods=5).mean())
seas.index=seas.index.droplevel(0)
key=pd.MultiIndex.from_arrays([lr.index.year,lr.index.month])
sig["IND_SEASON"]  =xsz(pd.DataFrame(seas.reindex(key).to_numpy(),index=lr.index,columns=lr.columns))

names=list(sig)
# align, lag one session (T-1 rule), drop warmup
idx=lr.index
P={k:v.shift(1).reindex(idx) for k,v in sig.items()}
valid=pd.concat([v.notna().all(axis=1) for v in P.values()],axis=1).all(axis=1)
idx=idx[valid]
print("common sample after warmup:",len(idx),idx.min().date(),"->",idx.max().date(),
      "= %.2f years"%((idx.max()-idx.min()).days/365.25))
A=np.stack([P[k].loc[idx].to_numpy() for k in names])   # (n_sig, T, 49)

T=A.shape[1]
C=np.zeros((len(names),len(names)))
for i in range(len(names)):
    for j in range(len(names)):
        x=A[i]-A[i].mean(axis=1,keepdims=True); y=A[j]-A[j].mean(axis=1,keepdims=True)
        num=(x*y).sum(axis=1); den=np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
        C[i,j]=np.nanmean(num/np.where(den==0,np.nan,den))
Cd=pd.DataFrame(C,index=names,columns=names)
pd.set_option("display.width",300); pd.set_option("display.max_columns",30)
print("\n--- mean daily cross-sectional correlation of POSITION vectors (49 industries) ---")
print(Cd.round(2).to_string())
off=C[~np.eye(len(names),dtype=bool)]
print("\nmean pairwise corr        : %+.3f"%off.mean())
print("mean |pairwise corr|      : %.3f"%np.abs(off).mean())
print("max |pairwise corr|       : %.3f"%np.abs(off).max())
ev=np.linalg.eigvalsh(C); ev=np.clip(ev,0,None)
neff=ev.sum()**2/ (ev**2).sum()
print("signals counted           : %d"%len(names))
print("effective rank (part.ratio): %.2f"%neff)
print("eigenvalues (desc)        :",np.round(ev[::-1],2))
cum_=np.cumsum(ev[::-1])/ev.sum()
print("PCs to reach 90%% of trace : %d"%(int(np.searchsorted(cum_,0.90))+1))
pairs=[(names[i],names[j],C[i,j]) for i in range(len(names)) for j in range(i+1,len(names))]
pairs.sort(key=lambda t:-abs(t[2]))
print("\ntop 6 |corr| pairs:")
for a,b,c in pairs[:6]: print("   %-14s %-14s %+.3f"%(a,b,c))
Cd.to_csv(f"{_REPO}/pilotage/mesures_brutes/firmes/twosigma/corr_industries.csv")
