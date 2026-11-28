"""Third pass: the correlation-BREAK latent, vol-orthogonalised, and its transitions.
Run from the regime-lab repo root with .venv/bin/python. No strategy return anywhere."""
import numpy as np, pandas as pd
px = pd.read_parquet("data/cache/trend_universe_m1.parquet")
start = pd.Timestamp("2003-07-16")
lp=np.log(px); dlp=lp.diff(); W=63
vol = (dlp.rolling(W).std()*np.sqrt(252)).median(axis=1).loc[start:]
full = px.loc[start:].columns[px.loc[start:].notna().all()]
R = dlp.loc[start:, full]; V=R.to_numpy(float); k=len(full); iu=np.triu_indices(k,1)
idx=[]; mc=[]; frob=[]
for e in range(252, len(V)+1):
    b=V[e-63:e]
    if np.isnan(b).any(): continue
    C=np.corrcoef(b,rowvar=False); C2=np.corrcoef(V[e-252:e],rowvar=False)
    idx.append(R.index[e-1]); mc.append(float(C[iu].mean()))
    frob.append(float(np.linalg.norm(C-C2,'fro')/np.sqrt(k*(k-1))))
cs=pd.DataFrame({"mean_corr":mc,"frob":frob}, index=pd.DatetimeIndex(idx))

def resid_on_vol(x, v, minp=756):
    j=pd.concat([x.rename('x'), v.rename('v')],axis=1).dropna()
    out=pd.Series(np.nan,index=j.index); xv=j['x'].to_numpy(); vv=j['v'].to_numpy()
    sx=sv=sxv=svv=0.0
    for i in range(len(j)):
        if i>=minp:
            n=i; mx=sx/n; mv=sv/n
            cov=sxv/n-mx*mv; var=svv/n-mv*mv
            beta=cov/var if var>0 else 0.0
            out.iloc[i]=xv[i]-(mx+beta*(vv[i]-mv))
        sx+=xv[i]; sv+=vv[i]; sxv+=xv[i]*vv[i]; svv+=vv[i]*vv[i]
    return out.dropna()

for name in ("mean_corr","frob"):
    raw=cs[name]; j=pd.concat([raw,vol],axis=1).dropna()
    print(f"\n{name}: raw corr with VOL63 pearson {j.iloc[:,0].corr(j.iloc[:,1]):+.3f} "
          f"spearman {j.iloc[:,0].corr(j.iloc[:,1],method='spearman'):+.3f}")
    r=resid_on_vol(raw, vol); j2=pd.concat([r,vol],axis=1).dropna()
    print(f"{name} residualised: corr pearson {j2.iloc[:,0].corr(j2.iloc[:,1]):+.3f} "
          f"spearman {j2.iloc[:,0].corr(j2.iloc[:,1],method='spearman'):+.3f} n={len(r)}")
    z=((r-r.expanding(252).mean())/r.expanding(252).std()).dropna()
    for kk,hh in ((0.5,5.0),(1.0,5.0)):
        gp=gm=0.0; n=0
        for val in z.to_numpy(float):
            gp=max(0.0,gp+val-kk); gm=max(0.0,gm-val-kk)
            if gp>hh or gm>hh: n+=1; gp=gm=0.0
        yr=(z.index[-1]-z.index[0]).days/365.25
        print(f"   CUSUM k={kk} h={hh}: alarms={n} per_year={n/yr:.2f}")
