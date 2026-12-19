import numpy as np, pandas as pd
TARGET="is_canceled"
CAT=["hotel","arrival_date_month","meal","market_segment","distribution_channel","reserved_room_type","deposit_type","agent","company","customer_type"]
NUM=["lead_time","arrival_date_week_number","arrival_date_day_of_month","stays_in_weekend_nights","stays_in_week_nights","adults","children","babies","is_repeated_guest","previous_cancellations","previous_bookings_not_canceled","adr"]
ENG=["total_guests","total_nights","weekend_share","has_history"]
RAW=CAT+NUM
def features(d):
    X=d[RAW].copy()
    for c in ("agent","company"):
        X[c]=pd.to_numeric(X[c],errors="coerce").map(lambda v:"None" if pd.isna(v) else str(int(v)))
    X["children"]=X.children.fillna(0)
    X["total_guests"]=X.adults+X.children+X.babies
    X["total_nights"]=X.stays_in_weekend_nights+X.stays_in_week_nights
    X["weekend_share"]=X.stays_in_weekend_nights/X.total_nights.replace(0,np.nan)
    X["has_history"]=((X.previous_cancellations+X.previous_bookings_not_canceled)>0).astype(int)
    return X
LIMITS={"lead_time":(0,737),"arrival_date_week_number":(1,53),"arrival_date_day_of_month":(1,31),"stays_in_weekend_nights":(0,20),"stays_in_week_nights":(0,50),"adults":(0,10),"children":(0,10),"babies":(0,5),"is_repeated_guest":(0,1),"previous_cancellations":(0,30),"previous_bookings_not_canceled":(0,80),"adr":(0.0,1000.0)}
MONTH_DAYS={"February":29,"April":30,"June":30,"September":30,"November":30}
def validate(r):
    """Return a list of human-readable problems; empty means the booking is valid."""
    e=[]
    for k in RAW:
        if r.get(k) is None or (isinstance(r[k],float) and r[k]!=r[k]): e.append(f"{k.replace('_',' ')} is required.");continue
        if k in NUM:
            try: v=float(r[k])
            except (TypeError,ValueError): e.append(f"{k.replace('_',' ')} must be a number.");continue
            lo,hi=LIMITS[k]
            if not lo<=v<=hi: e.append(f"{k.replace('_',' ')} must be between {lo} and {hi}.")
    if e: return e
    if r["adults"]+r["children"]+r["babies"]<1: e.append("At least one guest is required.")
    if r["stays_in_weekend_nights"]+r["stays_in_week_nights"]<1: e.append("At least one night is required.")
    if r["arrival_date_day_of_month"]>MONTH_DAYS.get(r["arrival_date_month"],31): e.append(f"{r['arrival_date_month']} does not have day {int(r['arrival_date_day_of_month'])}.")
    return e
def predict(b,r):
    X=features(pd.DataFrame([r]))
    return float(b["model"].predict_proba(X)[0,1]),X
def band(p,t): return "High" if p>=max(.5,t) else "Medium" if p>=t else "Low"
def explain(b,X):
    """SHAP contributions in log-odds for the tree model; positive values raise risk."""
    import shap
    pre,m=b["model"].named_steps["pre"],b["model"].named_steps["m"]
    v=shap.TreeExplainer(m).shap_values(pre.transform(X))
    v=v[...,1] if v.ndim==3 else v
    return pd.DataFrame(v,columns=NUM+ENG+CAT,index=X.index)
