"""Same measurement on the 46-instrument multi-asset universe. Position space only."""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
R=f"{_REPO}/"
px=pd.read_parquet(R+"data/cache/trend_universe_m1.parquet").sort_index()
print("universe",px.shape,px.index.min().date(),px.index.max().date())
cov=px.notna().sum()
print("instruments with <90%% coverage:",list(cov[cov<0.9*len(px)].index))
lr=np.log(px).diff()
def xsz(df):
    m=df.mean(axis=1); s=df.std(axis=1,ddof=0).replace(0,np.nan)
    return df.sub(m,axis=0).div(s,axis=0).clip(-3,3)
def tsz(df):  # time-series signal, scaled by own vol -> unit-ish exposure
    return (df/df.rolling(252).std()).clip(-3,3)
vol=lr.rolling(63).std()
sig={}
sig["TSMOM_12_1"]=tsz(lr.rolling(231).sum().shift(21)/ (vol*np.sqrt(231)))
sig["TSMOM_3M"]  =tsz(lr.rolling(63).sum()/(vol*np.sqrt(63)))
sig["TSMOM_1M"]  =tsz(lr.rolling(21).sum()/(vol*np.sqrt(21)))
sig["TSREV_5D"]  =tsz(-lr.rolling(5).sum()/(vol*np.sqrt(5)))
sig["TSREV_1D"]  =tsz(-lr/vol)
sig["BRKOUT_100"]=((px-px.rolling(100).min())/(px.rolling(100).max()-px.rolling(100).min())*2-1)
sig["BRKOUT_20"] =((px-px.rolling(20).min())/(px.rolling(20).max()-px.rolling(20).min())*2-1)
sig["XSMOM_12_1"]=xsz(lr.rolling(231).sum().shift(21)/(vol*np.sqrt(231)))
sig["XSREV_1M"]  =xsz(-lr.rolling(21).sum()/(vol*np.sqrt(21)))
sig["XS_LOWVOL"] =xsz(-np.log(vol))
sig["XS_CARRY_PX"]=xsz(-np.log(px/px.rolling(252).mean()))  # mean-reversion to 1y mean, value proxy
names=list(sig)
idx=px.index
P={k:v.shift(1).reindex(idx) for k,v in sig.items()}
# keep instruments present in all signals, days where >=30 instruments valid
stack=[]
for k in names: stack.append(P[k])
okmask=np.ones((len(idx),px.shape[1]),bool)
for s in stack: okmask &= s.notna().to_numpy()
nvalid=okmask.sum(axis=1)
keep=nvalid>=30
idx2=idx[keep]
print("days with >=30 instruments across all 11 signals: %d  %s -> %s = %.2f years"%(
    keep.sum(),idx2.min().date(),idx2.max().date(),(idx2.max()-idx2.min()).days/365.25))
A=np.stack([np.where(okmask,s.to_numpy(),np.nan)[keep] for s in stack])
C=np.zeros((len(names),len(names)))
for i in range(len(names)):
    for j in range(len(names)):
        x=A[i]-np.nanmean(A[i],axis=1,keepdims=True); y=A[j]-np.nanmean(A[j],axis=1,keepdims=True)
        num=np.nansum(x*y,axis=1); den=np.sqrt(np.nansum(x*x,axis=1)*np.nansum(y*y,axis=1))
        C[i,j]=np.nanmean(num/np.where(den==0,np.nan,den))
Cd=pd.DataFrame(C,index=names,columns=names)
pd.set_option("display.width",320); pd.set_option("display.max_columns",30)
print("\n--- mean daily cross-sectional correlation of POSITION vectors (46 instruments) ---")
print(Cd.round(2).to_string())
off=C[~np.eye(len(names),dtype=bool)]
ev=np.clip(np.linalg.eigvalsh(C),0,None)
print("\nsignals %d | mean corr %+.3f | mean |corr| %.3f | max |corr| %.3f"%(len(names),off.mean(),np.abs(off).mean(),np.abs(off).max()))
print("effective rank %.2f | eigenvalues %s"%(ev.sum()**2/(ev**2).sum(),np.round(ev[::-1],2)))
cum_=np.cumsum(ev[::-1])/ev.sum(); print("PCs for 90%% of trace: %d"%(int(np.searchsorted(cum_,0.90))+1))
pr=[(names[i],names[j],C[i,j]) for i in range(len(names)) for j in range(i+1,len(names))]
pr.sort(key=lambda t:-abs(t[2]))
print("top 5:",[(a,b,round(c,2)) for a,b,c in pr[:5]])
Cd.to_csv(f"{_REPO}/pilotage/mesures_brutes/firmes/twosigma/corr_multiasset.csv")
