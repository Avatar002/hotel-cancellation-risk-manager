import joblib,pandas as pd,pytest
from streamlit.testing.v1 import AppTest
from src.common import *
b=joblib.load("models/best_model.joblib")
def booking(): return dict(b["reference"])
def test_data():
    d=pd.read_csv("data/hotel_bookings.csv")
    assert d.shape==(119390,32) and set(d.is_canceled)=={0,1}
def test_no_leakage():
    assert not {"is_canceled","reservation_status","reservation_status_date","assigned_room_type","country"}&set(RAW)
def test_predict_unknown_and_missing():
    r=booking();r.update(agent="99999",meal="??",children=None)
    p,X=predict(b,r)
    assert 0<=p<=1 and explain(b,X).shape[1]==len(NUM+ENG+CAT)
def test_reload_consistent():
    assert predict(b,booking())[0]==predict(joblib.load("models/best_model.joblib"),booking())[0]
def test_validation():
    r=booking();r.update(adults=0,children=0,babies=0)
    assert validate(r)
@pytest.mark.parametrize("page",["Dashboard","Risk Prediction","Model Performance","Explainability","Dataset & Insights"])
def test_page(page):
    a=AppTest.from_file("../app.py",default_timeout=60).run()
    a.sidebar.radio[0].set_value(page).run()
    assert not a.exception
    if page=="Risk Prediction":
        a.button[0].click().run()
        assert not a.exception and len(a.metric)==3

def test_dedup_and_quality():
    d=pd.read_csv("data/hotel_bookings.csv");assert d.duplicated().sum()==31994 and len(d.drop_duplicates())==87396
def test_validation_ranges():
    for k,v in [("lead_time",-1),("adults",99),("adr",-5.0),("arrival_date_day_of_month",31)]:
        r=booking();r[k]=v
        if k=="arrival_date_day_of_month": r["arrival_date_month"]="February"
        assert validate(r),k
    r=booking();r["adr"]="abc";assert validate(r);r=booking();r["meal"]=None;assert validate(r)
    assert validate(booking())==[]
def test_threshold_bands():
    t=b["meta"]["threshold"];assert band(t-.01,t)=="Low" and band(t,t)=="Medium" and band(.9,t)=="High"
def test_saved_model_schema():
    assert b["meta"]["features"]==RAW and list(explain(b,features(pd.DataFrame([booking()]))).columns)==NUM+ENG+CAT
def test_shap_additivity():
    import numpy as np,shap
    X=features(pd.read_csv("data/hotel_bookings.csv").drop_duplicates().head(200))
    pre,m=b["model"].named_steps["pre"],b["model"].named_steps["m"]
    e=shap.TreeExplainer(m);v=e.shap_values(pre.transform(X));v=v[...,1] if v.ndim==3 else v
    assert np.abs(v.sum(1)+np.ravel(e.expected_value)[-1]-m.decision_function(pre.transform(X))).max()<1e-3

def test_probability_and_band_consistency():
    t=b["meta"]["threshold"]
    for adr in (20.0,99.0,300.0):
        r=booking();r["adr"]=adr;p,_=predict(b,r)
        assert 0<=p<=1 and (band(p,t)=="Low")==(p<t)
def test_missing_inputs_flagged_not_crash():
    r=booking();r["lead_time"]=None;assert validate(r);r=booking();del r["hotel"]
    assert validate(r)
def test_comparison_has_std_for_every_model():
    c=pd.read_csv("reports/model_comparison.csv")
    assert set(c.model)=={"LogisticRegression","RandomForest","HistGradientBoosting"} and all(k+"_std" in c for k in ("accuracy","precision","recall","f1","roc_auc","pr_auc"))
def test_pipeline_has_preprocessing_and_schema():
    assert list(b["model"].named_steps)==["pre","m"] and b["meta"]["features"]==RAW and 0<b["meta"]["threshold"]<1
