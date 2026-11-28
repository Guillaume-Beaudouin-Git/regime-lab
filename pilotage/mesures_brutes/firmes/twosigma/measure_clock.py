"""Time constant of a Two Sigma-style CONTEXT clustering.

Counts state transitions only. No strategy is built, no forward return is read.
The context space deliberately EXCLUDES every vol_* feature, so that the latent
variable is not volatility (admission axis 1).
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

R=f"{_REPO}/"
f=pd.read_parquet(R+"data/cache/features.parquet")
st=pd.read_parquet(R+"data/cache/states.parquet")

LIQ=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63"]
RATE=["rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m"]
DISP=["xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63"]
CHOP=["asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
CTX=LIQ+RATE+DISP+CHOP
VOLCOLS=[c for c in f.columns if c.startswith("vol_")]
print("context features:",len(CTX),"| vol_* features EXCLUDED:",len(VOLCOLS))
missing=[c for c in CTX if c not in f.columns]
print("missing:",missing)

X=f[CTX].dropna()
print("context panel:",X.shape,X.index.min().date(),"->",X.index.max().date())
yrs=(X.index.max()-X.index.min()).days/365.25
print("span %.2f years"%yrs)

Z=(X-X.mean())/X.std(ddof=0)
Zv=Z.to_numpy()

# realised vol of the equity proxy, for the "is it just vol again?" check
ca=pd.read_parquet(R+"data/raw/prices/cross_asset.parquet")
eq=ca[ca.series_id=="eq_us_large"].set_index("period")["value"].sort_index()
rv=np.log(eq).diff().rolling(21).std()*np.sqrt(252)
rv=rv.reindex(X.index).ffill()

def transitions(lab):
    return int((lab[1:]!=lab[:-1]).sum())

def smooth(lab,w):
    s=pd.Series(lab,index=X.index)
    return s.rolling(w).apply(lambda a: pd.Series(a).mode().iloc[0], raw=False).bfill().to_numpy()

rows=[]
for K in [3,4,5,6]:
    for name,mdl in [("kmeans",KMeans(n_clusters=K,n_init=20,random_state=0)),
                     ("gmm",GaussianMixture(n_components=K,covariance_type="full",random_state=0,n_init=5))]:
        lab=mdl.fit_predict(Zv)
        tr=transitions(lab); tpy=tr/yrs
        lab5=smooth(lab,5); lab21=smooth(lab,21)
        # is the partition just volatility?
        dfv=pd.DataFrame({"lab":lab,"rv":rv.to_numpy()}).dropna()
        gm=dfv.groupby("lab")["rv"].mean()
        # share of context-partition variance explained by rv alone (one-way R2)
        grand=dfv.rv.mean()
        ss_b=sum(len(g)*(g.rv.mean()-grand)**2 for _,g in dfv.groupby("lab"))
        ss_t=((dfv.rv-grand)**2).sum()
        eta2=ss_b/ss_t
        occ=pd.Series(lab).value_counts(normalize=True).sort_index().round(3).to_dict()
        rows.append(dict(K=K,model=name,transitions=tr,per_year=round(tpy,2),
                         tr_smooth5=transitions(lab5),tpy_smooth5=round(transitions(lab5)/yrs,2),
                         tr_smooth21=transitions(lab21),tpy_smooth21=round(transitions(lab21)/yrs,2),
                         eta2_rv=round(float(eta2),3),occ=occ))
out=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(out[["K","model","transitions","per_year","tpy_smooth5","tpy_smooth21","eta2_rv"]].to_string(index=False))
print()
for r in rows:
    print(r["K"],r["model"],"occupancy",r["occ"])
out.to_csv(f"{_REPO}/pilotage/mesures_brutes/firmes/twosigma/clock.csv",index=False)
