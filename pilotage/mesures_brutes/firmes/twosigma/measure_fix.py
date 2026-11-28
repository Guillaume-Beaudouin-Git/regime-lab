"""Two corrections I owe: MDE seed spread, and a placebo that actually matches the clock."""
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
idx=lr.index; W={k:v.shift(1).reindex(idx) for k,v in S.items()}
val=pd.concat([w.notna().all(axis=1) for w in W.values()],axis=1).all(axis=1); idx=idx[val]
Rt=ind.loc[idx].to_numpy()
Ws=np.stack([W[k].loc[idx].to_numpy() for k in S]); Ws=Ws/np.abs(Ws).sum(axis=2,keepdims=True)
legs=np.einsum('stn,tn->st',Ws,Rt); eq=legs.mean(axis=0)
def vt(x,t=0.10):
    s=pd.Series(x).rolling(63).std().shift(1)*np.sqrt(252); return x*np.clip(t/s.to_numpy(),0,3)
out=[]
for seed in range(8):
    rng=np.random.default_rng(seed)
    tl=np.repeat(rng.normal(0,0.5,size=(len(S),int(np.ceil(len(idx)/21)))),21,axis=1)[:,:len(idx)]
    w=np.clip(1/len(S)*(1+tl),0,None); w=w/w.sum(axis=0,keepdims=True)
    a=vt((legs*w).sum(axis=0)); b=vt(eq); m=~(np.isnan(a)|np.isnan(b))
    a,b=a[m]-np.nanmean(a[m]),b[m]-np.nanmean(b[m])
    out.append(mde(a,b,mean_block=63,draws=1500,seed=0).mde)
print("MDE across 8 tilt seeds (sd 0.50, mb 63, alpha .05): min %.3f  median %.3f  max %.3f"%(min(out),np.median(out),max(out)))
print("   -> report the range, not one seed. My earlier single-seed 0.238 was the low end.")
print()
f=pd.read_parquet(R+"data/cache/features.parquet")
CTX=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63",
     "rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m",
     "xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63",
     "asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
X=f[CTX].dropna(); Z=(X-X.mean())/X.std(ddof=0)
lab=pd.Series(KMeans(4,n_init=20,random_state=0).fit_predict(Z.to_numpy()),index=X.index).reindex(idx).ffill().astype(int)
runs=(lab!=lab.shift()).cumsum()
lens=lab.groupby(runs).size().to_numpy(); states=lab.groupby(runs).first().to_numpy()
occ=lab.value_counts(normalize=True).sort_index().to_numpy()
yrs=(idx.max()-idx.min()).days/365.25
def placebo_naive(seed):
    r=np.random.default_rng(seed); o=r.permutation(len(lens))
    return np.concatenate([np.full(l,s) for l,s in zip(lens[o],states[o])])[:len(lab)]
def placebo_fixed(seed):
    """permute lengths and states separately, and forbid a state repeating across a join"""
    r=np.random.default_rng(seed)
    L=lens[r.permutation(len(lens))]; St=states[r.permutation(len(states))].copy()
    for i in range(1,len(St)):
        if St[i]==St[i-1]:
            cand=[s for s in np.unique(states) if s!=St[i-1]]
            j=next((k for k in range(i+1,len(St)) if St[k] in cand),None)
            if j is not None: St[i],St[j]=St[j],St[i]
            else: St[i]=r.choice(cand)
    return np.concatenate([np.full(l,s) for l,s in zip(L,St)])[:len(lab)]
for nm,fn in [("naive episode shuffle",placebo_naive),("no-repeat shuffle",placebo_fixed)]:
    d=[fn(s) for s in range(200)]
    tr=[int((x[1:]!=x[:-1]).sum()) for x in d]
    oc=np.array([np.bincount(x,minlength=4)/len(x) for x in d])
    print("%-22s : %.2f transitions/yr (real %.2f)  occupancy max dev %.4f"%(
        nm,np.mean(tr)/yrs,(len(lens)-1)/yrs,np.abs(oc-occ).max()))
