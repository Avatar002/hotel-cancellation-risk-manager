"""Statistical EDA helpers: skewness, kurtosis, VIF. Run `python -m src.analysis` to write reports/."""
import numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt,seaborn as sns
from scipy.stats import skew,kurtosis
from src.common import *
BINARY=["is_repeated_guest","has_history"]
def clean(raw):
    d=raw.drop_duplicates()
    ok=(d[["adults","children","babies"]].fillna(0).sum(axis=1)>0)&(d.stays_in_weekend_nights+d.stays_in_week_nights>0)&(d.adr>=0)&(d.adr<5000)
    return d[ok].reset_index(drop=True)
def skew_kurt(X,cols):
    return pd.DataFrame({"skewness":[skew(X[c].dropna()) for c in cols],"excess_kurtosis":[kurtosis(X[c].dropna()) for c in cols]},index=cols).round(2).sort_values("skewness",key=abs,ascending=False)
def vif(X,cols):
    Z=X[cols].apply(pd.to_numeric);Z=Z.fillna(Z.median());Z=Z.loc[:,Z.std()>0];Z=(Z-Z.mean())/Z.std();out={}
    for c in Z:
        A=np.c_[Z.drop(columns=c).values,np.ones(len(Z))];y=Z[c].values
        res=y-A@np.linalg.lstsq(A,y,rcond=None)[0];out[c]=1/max(1-(1-res.var()/y.var()),1e-9)
    return pd.Series(out).sort_values(ascending=False)
if __name__=="__main__":
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold,cross_validate
    raw=pd.read_csv("data/hotel_bookings.csv");dd=raw.drop_duplicates();d=clean(raw);X,y=features(d),d[TARGET]
    cols=[c for c in NUM+ENG if c not in BINARY];sk=skew_kurt(X,cols);sk.to_csv("reports/skew_kurtosis.csv");print(sk)
    top=list(sk.index[:4]);fig,a=plt.subplots(2,4,figsize=(16,6))
    for i,c in enumerate(top):
        sns.histplot(X[c],bins=40,ax=a[0,i]).set_title(f"{c} (skew {sk.loc[c,'skewness']})");sns.histplot(np.log1p(X[c]),bins=40,ax=a[1,i]).set_title(f"log1p({c})")
    plt.tight_layout();plt.savefig("reports/figures/skewness.png",dpi=100);plt.close()
    base=[c for c in NUM if c not in BINARY];v=pd.concat([vif(X,base).rename("VIF raw numeric inputs"),vif(X,base+["total_guests","total_nights","weekend_share"]).rename("VIF with derived features")],axis=1).round(2);v.to_csv("reports/vif.csv");print(v)
    g=pd.util.hash_pandas_object(X,index=False).values;tr,_=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g));Xtr,ytr=X.iloc[tr],y.iloc[tr]
    cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=1).split(Xtr,ytr,g[tr]));sw=[c for c in sk.index if abs(sk.loc[c,"skewness"])>1 and c in NUM];rest=[c for c in NUM+ENG if c not in sw]
    def lr(log):
        n=[("s",make_pipeline(SimpleImputer(),FunctionTransformer(np.log1p),StandardScaler()),sw)] if log else [("s",make_pipeline(SimpleImputer(),StandardScaler()),sw)]
        r=cross_validate(make_pipeline(ColumnTransformer(n+[("r",make_pipeline(SimpleImputer(),StandardScaler()),rest),("c",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=20),CAT)]),LogisticRegression(max_iter=2000)),Xtr,ytr,cv=cv,scoring="average_precision")["test_score"]
        return f"{r.mean():.4f}±{r.std():.4f}"
    t=pd.DataFrame({"setting":[f"Logistic Regression, raw skewed features {sw}",f"Logistic Regression, log1p on those features"],"CV PR-AUC":[lr(False),lr(True)]});t.to_csv("reports/exp_logtransform.csv",index=False);print(t.to_string())
    pd.DataFrame({"metric":["rows","exact duplicates","invalid rows removed","rows after cleaning","cancellation rate: raw","cancellation rate: after dedup","cancellation rate: after cleaning","agent missing","company missing","children missing"],
      "before":[len(raw),int(raw.duplicated().sum()),"",len(raw),round(raw[TARGET].mean(),4),"","",int(raw.agent.isna().sum()),int(raw.company.isna().sum()),int(raw.children.isna().sum())],
      "after":[len(d),0,len(dd)-len(d),len(d),"",round(dd[TARGET].mean(),4),round(y.mean(),4),f"{int((X.agent=='None').sum())} coded 'None'",f"{int((X.company=='None').sum())} coded 'None'","0 (filled with 0)"]}).to_csv("reports/cleaning_before_after.csv",index=False)
    pd.DataFrame({"column":RAW+ENG,"type":["categorical"if c in CAT else"numerical"if c in NUM else"engineered numerical"for c in RAW+ENG]}).to_csv("reports/variable_types.csv",index=False)
    rows=[]
    for c in CAT:
        f=X[c].value_counts(normalize=True);rows.append({"column":c,"categories":len(f),"categories_below_1pct":int((f<.01).sum()),"rows_in_those_categories_pct":round(100*f[f<.01].sum(),2)})
    pd.DataFrame(rows).to_csv("reports/rare_categories.csv",index=False)
    fig,a=plt.subplots(1,4,figsize=(18,4))
    for ax,c in zip(a,["hotel","meal","customer_type","deposit_type"]): sns.countplot(x=X[c],hue=y.map({0:"kept",1:"canceled"}),ax=ax).set_title(f"{c} counts")
    plt.tight_layout();plt.savefig("reports/figures/count_plots.png",dpi=100)
