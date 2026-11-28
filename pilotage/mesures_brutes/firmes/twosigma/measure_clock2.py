"""Same count, but on a context space orthogonalised against realised volatility.

If the partition survives removing the vol axis, the latent variable genuinely is
not volatility. Transitions only; no strategy, no forward return.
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
X=f[CTX].dropna()
yrs=(X.index.max()-X.index.min()).days/365.25
ca=pd.read_parquet(R+"data/raw/prices/cross_asset.parquet")
eq=ca[ca.series_id=="eq_us_large"].set_index("period")["value"].sort_index()
lv=np.log(np.log(eq).diff().rolling(21).std()*np.sqrt(252)).reindex(X.index).ffill()
ok=lv.notna()&X.notna().all(axis=1)
X=X[ok]; lv=lv[ok]; yrs=(X.index.max()-X.index.min()).days/365.25
Z=(X-X.mean())/X.std(ddof=0)
v=((lv-lv.mean())/lv.std(ddof=0)).to_numpy()
# residualise every context column on log realised vol
Zr=Z.copy()
for c in Z.columns:
    b=np.dot(v,Z[c].to_numpy())/np.dot(v,v)
    Zr[c]=Z[c].to_numpy()-b*v
print("mean |corr| of context cols with log-rv : raw %.3f | residualised %.3f"%(
    np.mean([abs(np.corrcoef(v,Z[c])[0,1]) for c in Z.columns]),
    np.mean([abs(np.corrcoef(v,Zr[c])[0,1]) for c in Zr.columns])))
def tr(l): return int((l[1:]!=l[:-1]).sum())
def smooth(l,w,idx):
    return pd.Series(l,index=idx).rolling(w).apply(lambda a: pd.Series(a).mode().iloc[0],raw=False).bfill().to_numpy()
print("\nK  transitions  /yr   /yr(smooth21)  eta2_rv  occupancy")
res=[]
for K in [3,4,5,6]:
    lab=KMeans(n_clusters=K,n_init=20,random_state=0).fit_predict(Zr.to_numpy())
    d=pd.DataFrame({"lab":lab,"rv":lv.to_numpy()})
    g=d.rv.mean(); ssb=sum(len(x)*(x.rv.mean()-g)**2 for _,x in d.groupby("lab")); sst=((d.rv-g)**2).sum()
    l21=smooth(lab,21,X.index)
    occ=pd.Series(lab).value_counts(normalize=True).sort_index().round(3).to_dict()
    print(f"{K}  {tr(lab):5d}       {tr(lab)/yrs:5.2f}   {tr(l21)/yrs:6.2f}        {ssb/sst:.3f}   {occ}")
    res.append((K,tr(lab),tr(lab)/yrs,tr(l21)/yrs,float(ssb/sst)))
    if K==4:
        s=pd.Series(lab,index=X.index)
        runs=(s!=s.shift()).cumsum()
        ln=s.groupby(runs).size()
        print("   K=4 episode lengths: n=%d  median=%.0f  mean=%.1f  p90=%.0f sessions"%(len(ln),ln.median(),ln.mean(),ln.quantile(.9)))
        print("   K=4 episodes per state:", s.groupby([runs]).first().value_counts().sort_index().to_dict())
pd.DataFrame(res,columns=["K","transitions","per_year","per_year_sm21","eta2_rv"]).to_csv(
  f"{_REPO}/pilotage/mesures_brutes/firmes/twosigma/clock_resid.csv",index=False)
print("\nspan %.2f years, n=%d"%(yrs,len(X)))
