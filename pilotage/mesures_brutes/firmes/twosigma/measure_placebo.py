"""A placebo that matches BOTH the clock and the occupancy. Third attempt.

Attempt 1 (shuffle (length,state) pairs) lost 29% of the transitions to merged
joins. Attempt 2 (shuffle lengths and states independently) fixed the clock and
broke the occupancy by 0.304. This one keeps the pairs intact -- so the
occupancy is exact by construction -- and repairs same-state joins by SWAPPING
whole pairs, which cannot change the multiset.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from sklearn.cluster import KMeans
R=f"{_REPO}/"
f=pd.read_parquet(R+"data/cache/features.parquet")
CTX=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63",
     "rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m",
     "xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63",
     "asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
X=f[CTX].dropna(); Z=(X-X.mean())/X.std(ddof=0)
lab=pd.Series(KMeans(4,n_init=20,random_state=0).fit_predict(Z.to_numpy()),index=X.index).astype(int)
runs=(lab!=lab.shift()).cumsum()
lens=lab.groupby(runs).size().to_numpy(); states=lab.groupby(runs).first().to_numpy()
occ=lab.value_counts(normalize=True).sort_index().to_numpy()
yrs=(lab.index.max()-lab.index.min()).days/365.25
real_tr=len(lens)-1
def placebo(seed,tries=60):
    r=np.random.default_rng(seed)
    for _ in range(tries):
        o=r.permutation(len(lens)); L=lens[o].copy(); St=states[o].copy()
        for i in range(1,len(St)):
            if St[i]==St[i-1]:
                nxt=St[i+1] if i+1<len(St) else -1
                j=next((k for k in range(i+1,len(St)) if St[k]!=St[i-1] and St[k]!=nxt and
                        (k+1>=len(St) or St[k+1]!=St[i]) and St[k-1]!=St[i]),None)
                if j is None: break
                L[[i,j]]=L[[j,i]]; St[[i,j]]=St[[j,i]]
        if not (St[1:]==St[:-1]).any():
            return np.concatenate([np.full(l,s) for l,s in zip(L,St)])[:len(lab)]
    return None
d=[p for p in (placebo(s) for s in range(300)) if p is not None]
tr=np.array([int((x[1:]!=x[:-1]).sum()) for x in d])
oc=np.array([np.bincount(x,minlength=4)/len(x) for x in d])
print("real   : %d transitions = %.2f/yr | occupancy %s | %d episodes"%(real_tr,real_tr/yrs,np.round(occ,3),len(lens)))
print("placebo: %d draws accepted of 300"%len(d))
print("         transitions %.1f +/- %.1f = %.2f/yr"%(tr.mean(),tr.std(),tr.mean()/yrs))
print("         occupancy max abs deviation %.4f"%np.abs(oc-occ).max())
print("         clock error %.2f%%  <- matched on axis 2 as well as on occupancy"%(100*(tr.mean()-real_tr)/real_tr))
