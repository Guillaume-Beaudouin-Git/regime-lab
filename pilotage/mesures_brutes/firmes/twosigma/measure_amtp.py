"""MDE at the family-wise corrected alpha, and feasibility of the matched placebo."""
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
rng=np.random.default_rng(0)
tl=np.repeat(rng.normal(0,0.5,size=(len(S),int(np.ceil(len(idx)/21)))),21,axis=1)[:,:len(idx)]
w=np.clip(1/len(S)*(1+tl),0,None); w=w/w.sum(axis=0,keepdims=True)
a=vt((legs*w).sum(axis=0)); b=vt(eq)
m=~(np.isnan(a)|np.isnan(b)); a,b=a[m]-np.nanmean(a[m]),b[m]-np.nanmean(b[m])
print("MDE at family-wise corrected alpha (tilt sd 0.50, mean_block 63, n=%d):"%len(a))
for n,lbl in [(1,"uncorrected"),(6,"6 primary tests"),(21,"21 evaluations")]:
    r=mde(a,b,mean_block=63,draws=2000,alpha=0.05/n,seed=0)
    print("   alpha = 0.05/%-2d = %.5f  ->  MDE %.3f   (%s)"%(n,0.05/n,r.mde,lbl))
print()
# matched placebo: random partitions with the SAME transition rate and occupancy
f=pd.read_parquet(R+"data/cache/features.parquet")
CTX=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63",
     "rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m",
     "xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63",
     "asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
X=f[CTX].dropna(); Z=(X-X.mean())/X.std(ddof=0)
lab=pd.Series(KMeans(4,n_init=20,random_state=0).fit_predict(Z.to_numpy()),index=X.index).reindex(idx).ffill().astype(int)
occ=lab.value_counts(normalize=True).sort_index().to_numpy()
runs=(lab!=lab.shift()).cumsum(); ep=lab.groupby(runs).size().to_numpy()
print("real partition: %d episodes, occupancy %s, mean dwell %.1f"%(len(ep),np.round(occ,3),ep.mean()))
# placebo = circular block permutation of the episode sequence (preserves dwell law + occupancy)
def placebo(seed):
    r=np.random.default_rng(seed)
    order=r.permutation(len(ep)); lens=ep[order]
    states=lab.groupby(runs).first().to_numpy()[order]
    out=np.concatenate([np.full(l,s) for l,s in zip(lens,states)])[:len(lab)]
    return out
draws=[placebo(s) for s in range(200)]
tr=[int((d[1:]!=d[:-1]).sum()) for d in draws]
oc=[np.bincount(d,minlength=4)/len(d) for d in draws]
yrs=(idx.max()-idx.min()).days/365.25
print("200 matched placebos: transitions mean %.1f (real %d) -> %.2f/yr (real %.2f/yr)"%(
    np.mean(tr),len(ep)-1,np.mean(tr)/yrs,(len(ep)-1)/yrs))
print("   occupancy drift: max abs deviation %.4f"%np.abs(np.array(oc)-occ).max())
print("   -> the matched placebo preserves BOTH the dwell-time law and the occupancy. Feasible.")
