import sys,json,joblib,numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold,cross_validate,cross_val_predict
from sklearn.metrics import brier_score_loss,average_precision_score
from src.common import *
raw=pd.read_csv("data/hotel_bookings.csv");part=sys.argv[1];ENC=sys.argv[2] if len(sys.argv)>2 else "ordinal"
def prep(dedup=True,country=False):
    d=raw.drop_duplicates() if dedup else raw
    ok=(d[["adults","children","babies"]].fillna(0).sum(axis=1)>0)&(d.stays_in_weekend_nights+d.stays_in_week_nights>0)&(d.adr>=0)&(d.adr<5000)
    d=d[ok].reset_index(drop=True);X=features(d)
    if country: X["country"]=d.country.fillna("None")
    y=d[TARGET];g=pd.util.hash_pandas_object(X,index=False).values
    tr,_=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))
    return X.iloc[tr],y.iloc[tr],g[tr]
def make(m,enc,cat=CAT,eng=True,**kw):
    num=NUM+(ENG if eng else [])
    if m=="LR": pre=ColumnTransformer([("n",make_pipeline(SimpleImputer(),StandardScaler()),num),("c",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=100),cat)]);est=LogisticRegression(max_iter=2000)
    else:
        c=OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=100,sparse_output=False) if enc=="onehot" else OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,min_frequency=100)
        pre=ColumnTransformer([("n",SimpleImputer(),num),("c",c,cat)])
        est=RandomForestClassifier(n_estimators=80,random_state=42) if m=="RF" else HistGradientBoostingClassifier(random_state=42,categorical_features=list(range(len(num),len(num)+len(cat))) if enc=="native" else None,**kw)
    return Pipeline([("pre",pre),("m",est)])
Xtr,ytr,gtr=prep();cv=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(Xtr,ytr,gtr))
def ev(p,X=Xtr,y=ytr,cvs=cv):
    r=cross_validate(p,X,y,cv=cvs,scoring={"pr":"average_precision","roc":"roc_auc"})
    f=lambda k:f"{r[k].mean():.4f}±{r[k].std():.4f}"
    return {"PR-AUC":f("test_pr"),"ROC-AUC":f("test_roc"),"fit_s":round(r["fit_time"].mean(),1),"pred_s":round(r["score_time"].mean(),2)},r["test_pr"]
def save(n,rows): pd.DataFrame(rows).to_csv(f"reports/exp_{n}.csv",index=False);print(pd.DataFrame(rows).to_string())
if part=="enc":
    save("encoding_"+sys.argv[3],[{"model":m,"encoding":e,**ev(make(m,e))[0]} for m,e in [("LR","onehot"),("RF","ordinal"),("RF","onehot"),("HGB","ordinal"),("HGB","onehot"),("HGB","native")] if m==sys.argv[3]])
if part=="other":
    rows=[{"setting":"deduplicated, grouped CV (used)",**ev(make("HGB",ENC))[0]}]
    X2,y2,g2=prep(False);cv2=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(X2,y2,g2))
    rows+=[{"setting":"duplicates kept, grouped CV",**ev(make("HGB",ENC),X2,y2,cv2)[0]},{"setting":"duplicates kept, plain stratified CV",**ev(make("HGB",ENC),X2,y2,list(StratifiedKFold(5,shuffle=True,random_state=1).split(X2,y2)))[0]}]
    save("dedup",rows)
    X3,y3,g3=prep(True,True);cv3=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(X3,y3,g3))
    save("country",[{"setting":"without country (used)",**ev(make("HGB",ENC))[0]},{"setting":"with country",**ev(make("HGB",ENC,CAT+["country"]),X3,y3,cv3)[0]}])
    print(pd.crosstab(raw.country.fillna("None")=="PRT",raw[TARGET],normalize="index"))
    save("engineered",[{"setting":"engineered (used)",**ev(make("HGB",ENC))[0]},{"setting":"original only",**ev(make("HGB",ENC,eng=False))[0]}])
    prm=json.load(open("models/model_metadata.json"))["params"];prm={k[3:]:v for k,v in prm.items()}
    s={n:ev(p)[1] for n,p in {"LR":make("LR",ENC),"RF default":make("RF",ENC),"HGB default":make("HGB",ENC),"HGB tuned":make("HGB",ENC,**prm)}.items()}
    pd.DataFrame(s).to_csv("reports/exp_folds.csv",index=False);print(pd.DataFrame(s).round(4))
if part=="cal":
    prm=json.load(open("models/model_metadata.json"))["params"];prm={k[3:]:v for k,v in prm.items()}
    p=make("HGB",ENC,**prm);raw_oof=cross_val_predict(p,Xtr,ytr,cv=cv,method="predict_proba")[:,1]
    cal=np.zeros(len(ytr))
    for a,b in cv: cal[b]=CalibratedClassifierCV(make("HGB",ENC,**prm),method="isotonic",cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=2).split(Xtr.iloc[a],ytr.iloc[a],gtr[a]))).fit(Xtr.iloc[a],ytr.iloc[a]).predict_proba(Xtr.iloc[b])[:,1]
    def ece(q):
        i=np.minimum((q*10).astype(int),9);return sum(abs(ytr.values[i==k].mean()-q[i==k].mean())*(i==k).mean() for k in range(10) if (i==k).any())
    save("calibration",[{"version":n,"Brier":round(brier_score_loss(ytr,q),4),"ECE":round(ece(q),4),"PR-AUC":round(average_precision_score(ytr,q),4)} for n,q in [("raw",raw_oof),("isotonic (cross-fitted)",cal)]])
    from sklearn.calibration import calibration_curve
    for n,q in [("raw",raw_oof),("isotonic",cal)]:
        a,b=calibration_curve(ytr,q,n_bins=10);plt.plot(b,a,"o-",label=n)
    plt.plot([0,1],[0,1],"--");plt.legend();plt.title("Calibration, out-of-fold training predictions");plt.savefig("reports/figures/calibration_compare.png",dpi=110)
    rows=[]
    for t in [.2,.25,.3,.33,.4,.5,.6]:
        yp=raw_oof>=t;tp=(yp&(ytr==1)).sum();fp=(yp&(ytr==0)).sum();fn=(~yp&(ytr==1)).sum()
        rows.append({"threshold":t,"precision":round(tp/(tp+fp),3),"recall":round(tp/(tp+fn),3),"F1":round(2*tp/(2*tp+fp+fn),3),"FP":fp,"FN":fn,"cost(2*FN+FP)":2*fn+fp})
    save("thresholds",rows)
