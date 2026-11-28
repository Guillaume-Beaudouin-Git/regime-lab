"""Minimum detectable Sharpe difference for a selector-vs-control comparison.

BLINDING: both legs are demeaned before power.py sees them, so `observed` is
zero by construction and I cannot read any performance off this. Only the
bootstrap standard error -- which depends on second moments alone -- is used.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd, sys
sys.path.insert(0,str(_REPO))
from regime_lab.analysis.power import minimum_detectable_sharpe_difference as mde
R=f"{_REPO}/"
def wide(p):
    d=pd.read_parquet(R+p); return d.pivot_table(index="period",columns="series_id",values="value").sort_index()
ind=wide("data/raw/panels/industry_49.parquet")/100.0
ff=wide("data/raw/panels/factors_5.parquet")/100.0

def xsz(df):
    m=df.mean(axis=1); s=df.std(axis=1,ddof=0).replace(0,np.nan)
    return df.sub(m,axis=0).div(s,axis=0).clip(-3,3)
lr=np.log1p(ind.clip(lower=-0.95))
S={"MOM":xsz(lr.rolling(231).sum().shift(21)),"REV":xsz(-lr.rolling(21).sum()),
   "LTREV":xsz(-lr.rolling(1008).sum().shift(252)),"LOWVOL":xsz(-lr.rolling(63).std()),
   "SEAS":xsz(lr.rolling(252).sum().shift(252))}
# leg A: equal-weight blend of the library. leg B: a randomly-rotated selector.
idx=lr.index
W={k:v.shift(1).reindex(idx) for k,v in S.items()}
val=pd.concat([w.notna().all(axis=1) for w in W.values()],axis=1).all(axis=1)
idx=idx[val]
Rt=ind.loc[idx].to_numpy()
Ws=np.stack([W[k].loc[idx].to_numpy() for k in S])
Ws=Ws/np.abs(Ws).sum(axis=2,keepdims=True)          # unit gross per signal
legs=np.einsum('stn,tn->st',Ws,Rt)                   # (n_sig, T) daily returns
eq=legs.mean(axis=0)
rng=np.random.default_rng(0)
# a control that rotates between signals at a declared rate, carrying NO information
switch=np.repeat(rng.integers(0,len(S),size=int(np.ceil(len(idx)/21))),21)[:len(idx)]
sel=legs[switch,np.arange(len(idx))]
# vol-match both legs to 10% annual, as the protocol requires
def vt(x,t=0.10):
    s=pd.Series(x).rolling(63).std().shift(1)*np.sqrt(252)
    return (x*np.clip(t/s.to_numpy(),0,3))
a=vt(sel); b=vt(eq)
m=~(np.isnan(a)|np.isnan(b)); a,b=a[m],b[m]
a=a-a.mean(); b=b-b.mean()                           # BLINDING
print("paired sample n=%d  (%.2f years)"%(len(a),len(a)/252))
for mb in [21,63,126]:
    r=mde(a,b,mean_block=mb,draws=2000,seed=0)
    print("  mean_block %3d : SE %.4f   MDE(alpha .05, power .80) = %.3f   observed(blinded) %+.4f"%(mb,r.se,r.mde,r.observed))
print()
# how the MDE scales with sample length, on the same construction
for yrs in [10,15,20,23.2,31.6]:
    n=int(yrs*252); n=min(n,len(a))
    r=mde(a[-n:],b[-n:],mean_block=63,draws=1000,seed=1)
    print("  last %5.1f years (n=%5d): MDE %.3f"%(n/252,n,r.mde))
