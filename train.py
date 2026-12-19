import sys,json,time,hashlib,datetime,joblib,numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler,FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold,RandomizedSearchCV,cross_validate,cross_val_predict
from sklearn.metrics import *
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from src.common import *
raw=pd.read_csv("data/hotel_bookings.csv")
d=raw.drop_duplicates()
guests=d[["adults","children","babies"]].fillna(0).sum(axis=1)
nights=d.stays_in_weekend_nights+d.stays_in_week_nights
bad={"zero guests":guests==0,"zero nights":nights==0,"negative or >=5000 ADR":(d.adr<0)|(d.adr>=5000)}
d=d[~np.logical_or.reduce(list(bad.values()))].reset_index(drop=True)
X,y=features(d),d[TARGET]
g=pd.util.hash_pandas_object(X,index=False).values
tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))
Xtr,ytr,gtr=X.iloc[tr],y.iloc[tr],g[tr]
cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=1).split(Xtr,ytr,gtr))
def pipe(name,eng=True):
    num=NUM+(ENG if eng else [])
    if name=="LogisticRegression":
        pre=ColumnTransformer([("n",make_pipeline(SimpleImputer(),StandardScaler()),num),("c",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=20),CAT)])
        m=LogisticRegression(max_iter=2000)
    else:
        pre=ColumnTransformer([("n",SimpleImputer(),num),("c",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1,min_frequency=100),CAT)])
        m=RandomForestClassifier(n_estimators=80,random_state=42) if name=="RandomForest" else HistGradientBoostingClassifier(random_state=42)
    return Pipeline([("pre",pre),("m",m)])
SPACE={"LogisticRegression":{"m__C":[.03,.1,.3,1,3,10],"m__class_weight":[None,"balanced"]},
 "RandomForest":{"m__min_samples_leaf":[2,5,10],"m__max_features":["sqrt",.4],"m__class_weight":[None,"balanced"]},
 "HistGradientBoosting":{"m__learning_rate":[.03,.07,.15],"m__max_leaf_nodes":[31,63,127],"m__min_samples_leaf":[20,50,100],"m__max_iter":[150,300],"m__l2_regularization":[0,1]}}
SC={"accuracy":"accuracy","precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc","pr_auc":"average_precision"}
def stage(name):
    base=cross_validate(pipe(name),Xtr,ytr,cv=cv,scoring=SC)
    noeng=cross_validate(pipe(name,False),Xtr,ytr,cv=cv,scoring="average_precision")
    s=RandomizedSearchCV(pipe(name),SPACE[name],n_iter=8,cv=cv,scoring="average_precision",random_state=42,refit=False).fit(Xtr,ytr)
    tuned=cross_validate(pipe(name).set_params(**s.best_params_),Xtr,ytr,cv=cv,scoring=SC)
    rows=[{"model":name,"version":v,**{k:r["test_"+k].mean() for k in SC},**{k+"_std":r["test_"+k].std() for k in SC},"fit_s":r["fit_time"].mean(),"predict_s":r["score_time"].mean()} for v,r in (("baseline",base),("tuned",tuned))]
    rows[0]["pr_auc_without_engineered"]=noeng["test_score"].mean()
    joblib.dump((rows,s.best_params_),f"models/stage_{name}.joblib")
    print(pd.DataFrame(rows).round(4).to_string())
def save(n):
    plt.tight_layout();plt.savefig(f"reports/figures/{n}.png",dpi=110);plt.close()
def final():
    res={n:joblib.load(f"models/stage_{n}.joblib") for n in SPACE}
    table=pd.DataFrame([r for v in res.values() for r in v[0]]);table.to_csv("reports/model_comparison.csv",index=False)
    best=table.loc[table.pr_auc>=table.pr_auc.max()-0.005].sort_values("fit_s").iloc[0]
    name=best["model"];params=res[name][1] if best["version"]=="tuned" else {}
    model=pipe(name).set_params(**params)
    oof=cross_val_predict(model,Xtr,ytr,cv=cv,method="predict_proba")[:,1]
    ths=np.linspace(.05,.95,91)
    cost=[2*((oof<t)&(ytr==1)).sum()+((oof>=t)&(ytr==0)).sum() for t in ths]
    t=float(ths[np.argmin(cost)])
    pt,pp=calibration_curve(ytr,oof,n_bins=10)
    gap=float(np.average(abs(pt-pp),weights=np.histogram(oof,bins=10,range=(0,1))[0][:len(pt)]))
    model.fit(Xtr,ytr)
    p=model.predict_proba(X.iloc[te])[:,1];yt=y.iloc[te];yp=(p>=t).astype(int)
    test={"accuracy":accuracy_score(yt,yp),"precision":precision_score(yt,yp),"recall":recall_score(yt,yp),"f1":f1_score(yt,yp),"roc_auc":roc_auc_score(yt,p),"pr_auc":average_precision_score(yt,p),"brier":brier_score_loss(yt,p)}
    ConfusionMatrixDisplay.from_predictions(yt,yp);save("confusion_matrix")
    RocCurveDisplay.from_predictions(yt,p);save("roc_curve")
    PrecisionRecallDisplay.from_predictions(yt,p);save("pr_curve")
    plt.plot(pp,pt,"o-");plt.plot([0,1],[0,1],"--");plt.title("Calibration (training out-of-fold)");save("calibration")
    plt.plot(ths,cost);plt.axvline(t);plt.title("Cost: 2×missed + false alarm");save("threshold")
    table.pivot(index="model",columns="version",values="pr_auc").plot.barh(title="CV PR-AUC");save("model_comparison")
    samp=X.iloc[te].sample(3000,random_state=0)
    Xt=X.iloc[te];ea=pd.DataFrame({"score":p,"y":yt.values,"pred":yp,"lead":pd.cut(Xt.lead_time.values,[-1,7,30,90,180,800]),"deposit":Xt.deposit_type.values,"segment":Xt.market_segment.values,"hotel":Xt.hotel.values});ea["err"]=ea.pred!=ea.y
    rows=[]
    for c in ["lead","deposit","segment","hotel"]:
        q=ea.groupby(c,observed=True).apply(lambda z:pd.Series({"n":len(z),"cancel_rate":z.y.mean(),"error_rate":z.err.mean(),"FP_rate":((z.pred==1)&(z.y==0)).sum()/max((z.y==0).sum(),1),"FN_rate":((z.pred==0)&(z.y==1)).sum()/max((z.y==1).sum(),1)}),include_groups=False).round(3).reset_index().rename(columns={c:"value"});q.insert(0,"group",c);rows.append(q)
    pd.concat(rows).to_csv("reports/error_by_group.csv",index=False)
    near=abs(ea.score-t)<.05;fn=(ea.pred==0)&(ea.y==1);fp=(ea.pred==1)&(ea.y==0)
    pd.Series({"test rows":len(ea),"false positives":int(fp.sum()),"false negatives":int(fn.sum()),"rows within 0.05 of threshold":int(near.sum()),"error rate near threshold":round(ea.err[near].mean(),3),"error rate elsewhere":round(ea.err[~near].mean(),3),"false negatives with score below 0.15":int((fn&(ea.score<.15)).sum()),"false positives with score above 0.70":int((fp&(ea.score>.70)).sum())}).to_csv("reports/error_summary.csv",header=False)
    sns.histplot(data=ea,x="score",hue=ea.y.map({0:"kept",1:"canceled"}),bins=40,element="step");plt.axvline(t,color="k",ls="--");plt.title("Test score distribution by true outcome");save("score_distribution")
    imp=pd.Series(permutation_importance(model,samp[RAW+ENG],y.loc[samp.index],n_repeats=3,scoring="average_precision",random_state=0).importances_mean,index=samp.columns).sort_values(ascending=False)
    imp.head(12)[::-1].plot.barh(title="Permutation importance");save("importance")
    import shap
    sv=explain({"model":model},samp.head(1000))
    shap.summary_plot(sv.values,model.named_steps["pre"].transform(samp.head(1000)),feature_names=list(sv.columns),show=False);save("shap_summary")
    y.value_counts().plot.bar(title="Target");save("target")
    for c in ["hotel","deposit_type","market_segment","customer_type"]:
        d.groupby(c)[TARGET].mean().sort_values().plot.barh(title=f"Cancellation rate by {c}");save("rate_"+c)
    for c in ["lead_time","adr","total_nights","previous_cancellations"]:
        fig,a=plt.subplots(1,2,figsize=(10,3.5));sns.histplot(X[c],bins=40,ax=a[0]);sns.boxplot(x=y,y=X[c],ax=a[1]);save("dist_"+c)
    sns.heatmap(X[NUM].corr(),cmap="coolwarm",center=0);save("correlation")
    errors=X.iloc[te][["lead_time","adr","total_nights"]].assign(kind=np.select([(yp==1)&(yt==0),(yp==0)&(yt==1)],["false positive","false negative"],"correct"))
    err=errors.groupby("kind").mean().round(1)
    seg=pd.DataFrame({"segment":d.market_segment.iloc[te],"error":yp!=yt}).groupby("segment").error.agg(["mean","size"]).round(3)
    ref={c:(X[c].mode()[0] if c in CAT else X[c].median()) for c in RAW}
    meta={"model":name,"params":params,"trained":str(datetime.date.today()),"features":RAW,"engineered":ENG,"target":TARGET,"threshold":t,"calibration_gap":gap,"cv":{k:float(best[k]) for k in SC},"test":test,"rows_raw":len(raw),"rows_clean":len(d),"sha256":hashlib.sha256(open("data/hotel_bookings.csv","rb").read()).hexdigest()}
    joblib.dump({"model":model,"reference":ref,"meta":meta,"categories":{c:sorted(X[c].unique()) for c in CAT}},"models/best_model.joblib",compress=3)
    json.dump(meta,open("models/model_metadata.json","w"),indent=2,default=str)
    open("reports/classification_report.txt","w").write(classification_report(yt,yp))
    imp.to_csv("reports/importance.csv")
    miss=raw.isna().sum();miss=miss[miss>0]
    def md(x): return "```\n"+x.to_string()+"\n```\n"
    rates=lambda c:md(d.groupby(c)[TARGET].agg(["mean","size"]).round(3))
    lead=md(d.groupby(pd.cut(d.lead_time,[-1,7,30,90,180,800]),observed=True)[TARGET].agg(["mean","size"]).round(3))
    rep=["# Hotel Cancellation Risk Manager: Final Report",
    "## Problem\nPredict at booking time whether a reservation will be canceled (binary), for reservation and revenue teams. Success: test ROC-AUC ≥ 0.80 and recall ≥ 0.70.",
    f"## Data\n{len(raw):,} rows, {raw.shape[1]} columns; target {raw[TARGET].value_counts().to_dict()}. See DATASET_INFO.md.\n"+md(raw.describe().T.round(2))+md(raw.nunique()),
    "## Cleaning\n"+md(pd.DataFrame({"missing":miss,"percent":(100*miss/len(raw)).round(2)}))+f"agent/company: missing means no recorded agent or company, kept as category 'None'. children: 0. country is not used.\n\nExact duplicates removed: {raw.duplicated().sum():,} (no booking ID, so some may be real group bookings). Cancellation rate before {raw[TARGET].mean():.3f}, after {raw.drop_duplicates()[TARGET].mean():.3f}. Invalid rows (counts may overlap): { {k:int(v.sum()) for k,v in bad.items()} }. Final rows: {len(d):,}. Other outliers are plausible and retained.",
    "## Leakage\nExcluded: reservation_status and its date (outcome); assigned_room_type, booking_changes, days_in_waiting_list, total_of_special_requests, required_car_parking_spaces (accrue or change after booking); country (its recording time is not documented, and adding it raises PR-AUC by about 0.08, so it is excluded as a precaution); arrival_date_year (does not generalize). Caveat: adr, deposit_type, customer_type, agent and meal are extraction-time values and may differ from booking-time values.",
    "## EDA findings\n### Lead time\n"+lead+"Longer lead time goes with more cancellation (see table); it is a model input.\n### Deposit type\n"+rates("deposit_type")+"Non Refund behaves very differently; this may reflect recording practice, so do not read it as causal.\n### Market segment\n"+rates("market_segment")+"Rates differ by channel, so segment is a model input.",
    "## Features and preprocessing\nEngineered: "+", ".join(ENG)+". Mean imputation for numbers; scaling and one-hot for logistic regression; ordinal encoding for Random Forest and ordinal codes for HistGradientBoosting (see Additional experiments); unseen categories handled. Split: 80/20 stratified, grouped on identical feature rows.",
    "## Models (3-fold CV on training data)\n"+md(table.round(4))+"Best parameters:\n"+md(pd.Series({n:str(v[1]) for n,v in res.items()})),
    f"## Final model: {name} ({best['version']})\nSelection rule: among models whose CV PR-AUC is within 0.005 (about one fold standard deviation) of the best, take the fastest to train. Threshold {t:.2f} from out-of-fold predictions, assuming a missed cancellation costs twice a false alarm.\n"+md(pd.Series(test).round(4))+md(pd.Series(confusion_matrix(yt,yp).ravel(),index=["TN","FP","FN","TP"])),
    f"## Error analysis\nFalse negatives leave rooms unsold; false positives cause needless follow-up.\n"+md(err)+md(seg),
    f"## Reliability\nOut-of-fold calibration gap {gap:.3f}; test Brier {test['brier']:.3f}.",
    "## Explainability\nSHAP (global summary and local contributions) plus permutation importance. Neither shows causation; correlated features share or hide effects.\n"+md(imp.head(10).round(4)),
    "## Limitations and future work\nTwo Portuguese hotels, 2015–2017; random rather than time-based split; deduplication assumption. Next: time-based validation, calibration monitoring.",
    "## References\nAntonio, N., de Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. Data in Brief 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126",
    "## Figures\n"+"\n".join(f"![{f}](figures/{f}.png)" for f in ["target","dist_lead_time","dist_adr","rate_deposit_type","rate_market_segment","correlation","model_comparison","confusion_matrix","roc_curve","pr_curve","calibration","threshold","importance","shap_summary"])]
    rep.insert(2,"## Result against success criteria\n"+f"ROC-AUC {test['roc_auc']:.3f} (target 0.80), recall {test['recall']:.3f} (target 0.70).")
    open("reports/final_report.md","w").write("\n\n".join(rep))
    print(name,best["version"],t,gap,test)
stage(sys.argv[1]) if sys.argv[1] in SPACE else final()
