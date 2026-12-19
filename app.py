import joblib,pandas as pd,streamlit as st
from pathlib import Path
from src.common import *
st.set_page_config("Hotel Cancellation Risk Manager","🏨",layout="wide")
R=Path(__file__).parent
@st.cache_resource
def load(): return joblib.load(R/"models/best_model.joblib")
@st.cache_data
def data(): return pd.read_csv(R/"data/hotel_bookings.csv")
b=load();m=b["meta"]
st.title("🏨 Hotel Cancellation Risk Manager")
page=st.sidebar.radio("Navigate",["Dashboard","Risk Prediction","Model Performance","Explainability","Dataset & Insights"])
def figs(*names):
    cols=st.columns(2)
    for i,n in enumerate(names): cols[i%2].image(str(R/f"reports/figures/{n}.png"))
if page=="Dashboard":
    d=data();c=st.columns(4)
    c[0].metric("Raw bookings",f"{len(d):,}");c[1].metric("Cancellation rate (raw)",f"{d.is_canceled.mean():.1%}")
    c[2].metric("Test ROC-AUC",f"{m['test']['roc_auc']:.3f}");c[3].metric("Test recall",f"{m['test']['recall']:.1%}")
    figs("target","importance","rate_deposit_type","rate_market_segment")
elif page=="Risk Prediction":
    with st.form("booking"):
        c=st.columns(3);r={}
        for i,k in enumerate(CAT):
            opts=b["categories"][k]
            r[k]=c[i%3].selectbox(k.replace("_"," ").title(),opts,index=opts.index(b["reference"][k]))
        for i,k in enumerate(NUM):
            lo,hi=LIMITS[k];f=k=="adr";r[k]=c[i%3].number_input(k.replace("_"," ").title(),min_value=float(lo) if f else int(lo),max_value=float(hi) if f else int(hi),value=float(b["reference"][k]) if f else int(b["reference"][k]))
        go=st.form_submit_button("Assess risk",type="primary")
    if go:
        errors=validate(r)
        if errors:
            for e in errors: st.error(e)
        else:
            p,X=predict(b,r);t=m["threshold"];st.session_state.X=X
            c=st.columns(3);c[0].metric("Risk probability (estimate)" if m["calibration_gap"]<.03 else "Risk score",f"{p:.1%}")
            c[1].metric("Prediction","Likely to cancel" if p>=t else "Likely to keep");c[2].metric("Risk band",band(p,t))
            st.caption(f"Threshold {t:.2f}. Medium starts at the threshold, High at 0.50 or above. Decision support only, not a guarantee.")
elif page=="Model Performance":
    st.dataframe(pd.read_csv(R/"reports/model_comparison.csv"),hide_index=True)
    st.json(m["test"]);st.code((R/"reports/classification_report.txt").read_text())
    figs("confusion_matrix","roc_curve","pr_curve","calibration","calibration_compare","threshold","model_comparison")
    for n,t in [("thresholds","Threshold trade-offs (training out-of-fold, hypothetical cost 2×FN + FP)"),("calibration","Calibration comparison"),("encoding_HGB","Encoding comparison, HistGradientBoosting")]:
        st.subheader(t);st.dataframe(pd.read_csv(R/f"reports/exp_{n}.csv"),hide_index=True)
    rep=(R/"reports/final_report.md").read_text()
    st.markdown(rep[rep.index("## Error analysis"):rep.index("## Reliability")])
elif page=="Explainability":
    st.subheader("Overall");figs("shap_summary","importance")
    st.subheader("Last assessed booking")
    if "X" not in st.session_state: st.info("Assess a booking on the Risk Prediction page first.")
    else:
        s=explain(b,st.session_state.X).iloc[0];top=s[s.abs().sort_values(ascending=False).index[:10]]
        st.bar_chart(top,horizontal=True)
        for k,v in top.head(5).items():
            st.write(f"**{k.replace('_',' ')}** = {st.session_state.X.iloc[0][k]} {'raised' if v>0 else 'lowered'} the estimated risk.")
        st.caption("These describe the model, not causes of cancellation.")
else:
    st.markdown((R/"DATASET_INFO.md").read_text())
    rep=(R/"reports/final_report.md").read_text()
    st.markdown(rep[rep.index("## Cleaning"):rep.index("## Features")])
    figs("dist_lead_time","dist_adr","dist_total_nights","correlation","rate_hotel","rate_customer_type")
