"""Turnover of each candidate signal, and the extra turnover a state-driven tilt adds.

Position space only. Turnover is |dw| summed cross-sectionally -- it says what
trades, never what it earns.
"""
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[4]   # the repository root

import numpy as np, pandas as pd
from sklearn.cluster import KMeans
R=f"{_REPO}/"
def wide(p):
    d=pd.read_parquet(R+p); return d.pivot_table(index="period",columns="series_id",values="value").sort_index()
ind=wide("data/raw/panels/industry_49.parquet")/100.0
ff=wide("data/raw/panels/factors_5.parquet")/100.0
def xsz(df):
    m=df.mean(axis=1); s=df.std(axis=1,ddof=0).replace(0,np.nan)
    return df.sub(m,axis=0).div(s,axis=0).clip(-3,3)
lr=np.log1p(ind.clip(lower=-0.95)); mkt=ff["ff_mkt-rf"].reindex(lr.index)
cov=lr.rolling(252).cov(mkt); var=mkt.rolling(252).var()
mon=lr.groupby([lr.index.year,lr.index.month]).sum(); mon.index=pd.MultiIndex.from_tuples(mon.index,names=["y","m"])
seas=mon.groupby(level="m").apply(lambda g: g.shift(1).rolling(10,min_periods=5).mean()); seas.index=seas.index.droplevel(0)
key=pd.MultiIndex.from_arrays([lr.index.year,lr.index.month])
S={
 "IND_MOM_12_1":xsz(lr.rolling(231).sum().shift(21)),
 "IND_MOM_6_1": xsz(lr.rolling(105).sum().shift(21)),
 "IND_REV_1M":  xsz(-lr.rolling(21).sum()),
 "IND_REV_1W":  xsz(-lr.rolling(5).sum()),
 "IND_LTREV":   xsz(-lr.rolling(1008).sum().shift(252)),
 "IND_LOWVOL":  xsz(-lr.rolling(63).std()),
 "IND_VOLMOM":  xsz(-(lr.rolling(63).std()-lr.rolling(252).std())),
 "IND_SKEW":    xsz(-lr.rolling(63).skew()),
 "IND_LOWBETA": xsz(-cov.div(var,axis=0)),
 "IND_LOWCORR": xsz(-lr.rolling(126).corr(lr.mean(axis=1))),
 "IND_SEASON":  xsz(pd.DataFrame(seas.reindex(key).to_numpy(),index=lr.index,columns=lr.columns)),
}
idx=lr.index
W={k:v.shift(1).reindex(idx) for k,v in S.items()}
val=pd.concat([w.notna().all(axis=1) for w in W.values()],axis=1).all(axis=1); idx=idx[val]
print("library sample: %d sessions  %s -> %s  = %.2f years, 11 signals, 49 legs"%(
    len(idx),idx.min().date(),idx.max().date(),(idx.max()-idx.min()).days/365.25))
Wn={k:(lambda a: a/np.abs(a).sum(axis=1).values[:,None])(W[k].loc[idx]) for k in S}
print("\nsignal          annual turnover (x gross)   cost at 5bp RT   at 10bp RT")
tot=0
for k,w in Wn.items():
    t=np.abs(np.diff(w.to_numpy(),axis=0)).sum(axis=1).mean()*252
    tot+=t
    print("  %-13s %8.1f                  %6.2f%%/yr       %5.2f%%/yr"%(k,t,t*5/10000*100,t*10/10000*100))
eqt=np.abs(np.diff(np.mean([w.to_numpy() for w in Wn.values()],axis=0),axis=0)).sum(axis=1).mean()*252
print("\n  EQUAL-WEIGHT BLEND (the control): %.1f x/yr -> %.2f%%/yr at 5bp, %.2f%%/yr at 10bp"%(eqt,eqt*5/10000*100,eqt*10/10000*100))
# incremental turnover from a state tilt
f=pd.read_parquet(R+"data/cache/features.parquet")
CTX=["fin_nfci","fin_nfci_chg13w","cre_baa","cre_baa_chg63","cre_quality","cre_quality_chg63",
     "rat_slope_10y2y","rat_slope_10y2y_chg63","rat_slope_10y3m_chg63","rat_cash_chg12m",
     "xs_dispersion_ind","xs_dispersion_szbm","xs_avg_corr","xs_absorption","xs_absorption_chg","xs_breadth_63",
     "asy_vr_5","asy_vr_20","asy_hurst","mom_breadth_200d"]
X=f[CTX].dropna(); Z=(X-X.mean())/X.std(ddof=0)
lab=pd.Series(KMeans(4,n_init=20,random_state=0).fit_predict(Z.to_numpy()),index=X.index).reindex(idx).ffill()
rng=np.random.default_rng(0)
arr=np.stack([w.to_numpy() for w in Wn.values()])
print("\n  extra turnover from a state-driven tilt (random map, 4 states, 11 signals):")
for d in [0.25,0.50,1.00]:
    M=rng.normal(0,d,size=(4,len(S)))
    wts=np.clip(1/len(S)*(1+M[lab.astype(int).to_numpy()]),0,None); wts=wts/wts.sum(axis=1,keepdims=True)
    blend=np.einsum('ts,stn->tn',wts,arr)
    t=np.abs(np.diff(blend,axis=0)).sum(axis=1).mean()*252
    print("     tilt sd %.2f : %.1f x/yr  (+%.1f vs control) -> +%.3f%%/yr at 5bp"%(d,t,t-eqt,(t-eqt)*5/10000*100))
