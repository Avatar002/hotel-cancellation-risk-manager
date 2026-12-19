import json,subprocess,pandas as pd
from src.common import TARGET,CAT,NUM
raw=pd.read_csv("data/hotel_bookings.csv")
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
m=json.load(open("models/model_metadata.json"));T=m["test"]
csv=lambda n:"\n```\n"+pd.read_csv(f"reports/exp_{n}.csv").drop(columns=["pred_s"],errors="ignore").to_string(index=False)+"\n```\n\n"
_f=pd.read_csv('reports/exp_folds.csv');rep=open("reports/final_report.md").read().split("\n\n## Additional experiments")[0].split("\n\n## Why machine learning")[0]
rep=rep.replace("## Problem\n","## Problem\nIntended users: hotel managers, reservation teams, revenue management and customer service. ")
cmp=pd.read_csv("reports/model_comparison.csv")
vifd=pd.read_csv("reports/vif.csv",index_col=0);es=pd.read_csv("reports/error_summary.csv",header=None,index_col=0)[1];eg=pd.read_csv("reports/error_by_group.csv");sk=pd.read_csv("reports/skew_kurtosis.csv",index_col=0);lg=pd.read_csv("reports/exp_logtransform.csv")
pm=lambda ks:pd.DataFrame({"model":cmp.model,"version":cmp.version,**{k:[f"{a:.3f}±{b:.3f}" for a,b in zip(cmp[k],cmp[k+"_std"])] for k in ks}}).to_string(index=False)
blk=lambda x:"\n```\n"+x+"\n```\n\n"
def g(c,v,col): return eg[(eg.group==c)&(eg.value==v)][col].iloc[0]
rt=cmp.query("model=='RandomForest' and version=='tuned'").iloc[0];ht=cmp.query("model=='HistGradientBoosting' and version=='tuned'").iloc[0]
extra=f"""## Why machine learning
Cancellation depends on many interacting booking attributes (lead time, channel, agent, deposit terms, guest history), and the hotel keeps thousands of past bookings with known outcomes. A supervised classifier can learn these patterns from labeled history, whereas a fixed rule would capture only a few of them. The output is a risk estimate that supports, not replaces, staff judgement.

## Variable types and data quality
{blk(pd.read_csv("reports/variable_types.csv").groupby("type").column.apply(lambda c:", ".join(c)).to_string())}{blk(pd.read_csv("reports/cleaning_before_after.csv").to_string(index=False))}Duplicates change the cancellation rate from {raw[TARGET].mean():.3f} to {raw.drop_duplicates()[TARGET].mean():.3f}. ADR outliers above the IQR fence are plausible high-season rates and were kept; only negative or implausible (5000 or more) values were removed. Boxplots are in the distribution figures.

![Count plots of selected categorical variables](figures/count_plots.png)

Rare categories (below 1% of rows):
{blk(pd.read_csv("reports/rare_categories.csv").to_string(index=False))}Rare categories matter mainly for agent and company, which have hundreds of codes. In preprocessing, categories seen fewer than 100 times are grouped, and unseen categories are handled safely.

## Skewness, kurtosis and VIF
{blk(sk.to_string())}The count features previous_cancellations, babies, adults and previous_bookings_not_canceled are extremely skewed (skewness 20 to 34) with very heavy tails, because almost all bookings have zero. Lead time (1.42) and ADR (0.93) are moderately skewed. Arrival week and day are roughly symmetric. Tree models are unaffected by monotone transformations. For Logistic Regression, log1p on the skewed features changed CV PR-AUC as follows:
{blk(lg.to_string(index=False))}The transformation helps the linear model, but it stays well below the tree models, and it was not needed for the selected model, so the final pipeline applies no transformation.

![Most skewed features before and after log1p](figures/skewness.png)

Variance inflation factors were computed with a linear regression of each feature on the others, only for continuous and count inputs. Binary flags and categorical variables were excluded because VIF measures linear dependence among numeric predictors, and one-hot dummies produce misleading values. Missing values were median-filled and constant columns dropped.
{blk(vifd.map(lambda v:"–" if pd.isna(v) else "perfect (>1e6)" if v>1e6 else f"{v:.2f}").to_string())}For the raw numeric inputs the largest VIF is {vifd.iloc[:,0].max():.2f}, far below the usual warning levels of 5 to 10, so there is no problematic multicollinearity. The derived totals (total_nights, total_guests) are exact sums of other columns, so their VIF is effectively infinite (shown as perfect collinearity). This does not harm tree models, and Logistic Regression uses L2 regularization, but it is the reason derived totals should not be added to an unregularized linear model.

## Model comparison with variability (3-fold grouped CV, mean±std)
{blk(pm(["accuracy","precision","recall"]))}{blk(pm(["f1","roc_auc","pr_auc"]))}Tuned Random Forest (PR-AUC {rt.pr_auc:.4f}±{rt.pr_auc_std:.4f}) and tuned HistGradientBoosting ({ht.pr_auc:.4f}±{ht.pr_auc_std:.4f}) differ by {abs(rt.pr_auc-ht.pr_auc):.4f}, less than one standard deviation, so they are statistically tied and neither is claimed better. HistGradientBoosting was chosen because it trains fastest ({ht.fit_s:.1f}s against {rt.fit_s:.1f}s per fit). Logistic Regression is clearly weaker, and tuning barely changes it. Tuning gave small gains for HistGradientBoosting and a clear gain for Random Forest ({cmp.query("model=='RandomForest' and version=='baseline'").pr_auc.iloc[0]:.4f} to {rt.pr_auc:.4f}). Each search tried 8 randomized candidates on the same folds, scored by PR-AUC.

## Extended error analysis (test set, threshold {m["threshold"]:.2f})
Confusion matrix: of {int(es["test rows"]):,} test bookings the model raised {int(es["false positives"]):,} false alarms (predicted canceled, was kept) and missed {int(es["false negatives"]):,} cancellations. Precision {T["precision"]:.3f} means about half of the alerts are real cancellations; recall {T["recall"]:.3f} means the model finds about {T["recall"]:.0%} of cancellations. F1 {T["f1"]:.3f}, ROC-AUC {T["roc_auc"]:.3f}, PR-AUC {T["pr_auc"]:.3f} and Brier score {T["brier"]:.3f} complete the picture. The threshold is the score above which a booking is flagged; it sits below 0.50 because, under the assumed scenario in which a missed cancellation costs twice a false alarm, flagging more bookings is cheaper. This 2:1 ratio is a hypothetical business scenario, not a verified hotel cost; the cost curve is in the threshold figure.

![Score distribution on the test set](figures/score_distribution.png)

Difficult examples: {int(es["rows within 0.05 of threshold"]):,} bookings score within 0.05 of the threshold, and the error rate there is {es["error rate near threshold"]:.1%} against {es["error rate elsewhere"]:.1%} elsewhere. Confident mistakes exist as well: {int(es["false negatives with score below 0.15"]):,} of the missed cancellations scored below 0.15, and {int(es["false positives with score above 0.70"]):,} false alarms scored above 0.70.
{blk(eg.to_string(index=False))}Observations from the table: cancellations with lead time up to 7 days are rare ({g("lead","(-1, 7]","cancel_rate"):.1%}) and {g("lead","(-1, 7]","FN_rate"):.0%} of them are missed. Online TA bookings have a {g("segment","Online TA","FP_rate"):.0%} false-alarm rate among bookings that were kept, because their cancellation base rate is high ({g("segment","Online TA","cancel_rate"):.1%}); Direct, Corporate and Offline TA bookings have the opposite pattern, with {g("segment","Direct","FN_rate"):.0%}, {g("segment","Corporate","FN_rate"):.0%} and {g("segment","Offline TA/TO","FN_rate"):.0%} of cancellations missed. Non Refund bookings (n={int(g("deposit","Non Refund","n"))}) are too few to draw firm conclusions. Possible reasons, offered as hypotheses rather than proven causes: the model sees only booking-time attributes, so cancellations caused by later events cannot be predicted; short-lead cancellations are rare and have few distinctive features; and a channel or agent code can act as a proxy for typical behaviour, which pushes whole segments up or down.

Practical implications: a false alarm may trigger an unnecessary reconfirmation call or a more cautious overbooking decision, which costs staff time and could annoy a guest who would have stayed. A missed cancellation leaves a room unsold at short notice. Alerts should therefore support staff judgement and not trigger automatic action.

## Application Description and Implementation
**Purpose.** The Hotel Cancellation Risk Manager is a local Streamlit web application that lets reservation and revenue teams estimate how likely a new booking is to be canceled and see which factors drive the estimate.

**Pages.** Dashboard (booking counts, raw cancellation rate of {raw[TARGET].mean():.1%}, test ROC-AUC and recall, charts); Risk Prediction (the booking form); Model Performance (comparison tables, ROC, precision-recall, calibration and threshold figures, error analysis); Explainability (global SHAP summary and permutation importance, plus a local explanation of the last assessed booking); Dataset & Insights (provenance, cleaning summary and EDA figures).

**Entering a booking.** The form has {len(CAT)} dropdowns, filled with the categories seen in training, and {len(NUM)} numeric fields with minimum and maximum values (for example lead time 0 to 737, adults 0 to 10). Derived features (total guests, total nights, weekend share, history flag) are computed automatically.

**Validation and errors.** Before prediction the app checks that no field is missing, that numbers are numeric and inside their ranges, that there is at least one guest and one night, and that the arrival day exists in the chosen month (for example, no 31 February). Problems are shown as plain error messages and no prediction is made. If a category was not seen in training, the saved pipeline encodes it as unknown instead of failing; this is covered by an automated test.

**Prediction.** The app loads the saved fitted pipeline (models/best_model.joblib) once. The same pipeline contains the imputers, encoders and the {m["model"]} model, so the form data pass through exactly the preprocessing used in training. The model's predicted probability is shown as "Risk probability (estimate)". The label is justified because the out-of-fold calibration error was {m["calibration_gap"]:.3f}, below the 0.03 limit set in the code. The prediction is "Likely to cancel" when the probability reaches the selected threshold of {m["threshold"]:.2f}. The risk band is Low below the threshold, Medium from the threshold up to 0.50, and High at 0.50 and above.

**Interpreting results.** A probability of 36% means that about 36 of 100 similar historical bookings were canceled, not that this booking will be. Results support decisions and are not guarantees. The local explanation lists the features that raised or lowered the score (SHAP values in log-odds); these describe the model's behaviour, not causes of cancellation.

**Launching locally.** After installing the requirements, run `streamlit run app.py` from the project folder (full PowerShell commands are in the README).

![Dashboard](screenshots/1_dashboard.png){{width=90%}}

*Figure: Dashboard with dataset statistics, test performance and key charts.*

![Booking form](screenshots/2_booking_form.png){{width=90%}}

*Figure: Booking input form with dropdowns and range-checked numeric fields.*

![Prediction result](screenshots/3_prediction_result.png){{width=90%}}

*Figure: A successful prediction showing probability estimate, predicted class and risk band.*

![Explainability page](screenshots/4_explainability.png){{width=90%}}

*Figure: Global SHAP summary, permutation importance and local contributions for the assessed booking.*

![Model performance page](screenshots/5_model_performance.png){{width=90%}}

*Figure: Model comparison tables, curves and threshold trade-offs.*
"""
add=f"""## Additional experiments (5-fold grouped CV on the training split, mean±std)

### Categorical encoding
{csv("encoding_LR")}{csv("encoding_RF")}{csv("encoding_HGB")}Ordinal codes impose an arbitrary order on categories such as agent or market segment. For HistGradientBoosting, ordinal, one-hot and native categorical handling tie within one standard deviation, and one-hot is slower. Ordinal codes were kept because SHAP's tree explainer is not valid with native categorical splits (we measured an additivity error of 4.9 log-odds), and explanations are a requirement. For Random Forest, one-hot was slightly worse and slower. Trees can split ordinal codes repeatedly, which limits the harm of the arbitrary order.

### Duplicates
{csv("dedup")}Removing {31994:,} exact duplicates lowers the apparent score sharply. Repeated rows over-weight a few very common booking patterns, which makes the task look easier. A plain stratified CV on the raw data is higher still because identical rows land on both sides of a split. Results on the raw data are therefore inflated, and deduplication is retained. Caveat: with no booking ID, some duplicates could be genuine bookings, such as group reservations made together.

### Country
{csv("country")}Adding country raises PR-AUC by about 0.08, a large jump for one field. The dataset documentation we reviewed does not say when country is recorded, so we cannot confirm that it is known at booking time, and we make no claim about why the gain appears. Excluding it is a precaution: if a hotel confirms that country is captured when the booking is made, it could be added and re-evaluated.

### Engineered features
{csv("engineered")}The engineered features add only about 0.002 PR-AUC, which is within one standard deviation, so their benefit is small. They are kept as cheap and interpretable.

### Model stability across folds
\n```\n{pd.read_csv("reports/exp_folds.csv").round(4).to_string()}\n```\n\nTuned HistGradientBoosting beats default Random Forest in 5 of 5 folds (mean paired difference {(_f["HGB tuned"]-_f["RF default"]).mean():.3f}, std {(_f["HGB tuned"]-_f["RF default"]).std():.3f}). In the tuning comparison, tuned Random Forest (PR-AUC {cmp.query("model=='RandomForest' and version=='tuned'").pr_auc.iloc[0]:.4f}) and tuned HistGradientBoosting ({cmp.query("model=='HistGradientBoosting' and version=='tuned'").pr_auc.iloc[0]:.4f}) differ by less than one standard deviation, so we do not claim either is better. HistGradientBoosting was selected under the stated rule because it trains fastest. All three searches used 8 randomized candidates with the same folds.

### Calibration
{csv("calibration")}![](figures/calibration_compare.png)

Raw out-of-fold scores are already well calibrated (ECE about 0.005), and isotonic calibration did not improve Brier score or ECE, so no calibration step is applied and the app shows the output as an estimated probability.

### Threshold comparison (hypothetical cost: a missed cancellation costs 2 and a false alarm costs 1)
{csv("thresholds")}The cost curve is flat between 0.30 and 0.40. The deployed threshold of {m["threshold"]:.2f} is the minimum on 3-fold out-of-fold predictions. The cost assumption is hypothetical, not measured.

## Conclusion
A booking-time model using HistGradientBoosting reaches test ROC-AUC {T["roc_auc"]:.3f}, PR-AUC {T["pr_auc"]:.3f}, recall {T["recall"]:.3f} and precision {T["precision"]:.3f} at threshold {m["threshold"]:.2f}. It meets the recall 0.70 target and narrowly misses the ROC-AUC 0.80 target. Lead time, previous cancellations, agent, deposit type and market segment matter most by permutation importance. These are associations, not causes. Removing leakage-prone fields and duplicates lowers scores but gives a more honest estimate. Limitations: two Portuguese hotels from 2015 to 2017, a random rather than time-based split, and unverifiable booking-time status of some fields."""
open("reports/final_report.md","w").write(rep+"\n\n"+extra+"\n\n"+add)
subprocess.run("cd reports && pandoc final_report.md -o /tmp/r.docx --toc --resource-path=. -V geometry:margin=1in && soffice --headless --convert-to pdf --outdir . /tmp/r.docx >/dev/null 2>&1 && mv r.pdf final_report.pdf",shell=True,check=True)
# deck
P=Presentation();P.slide_width=Inches(13.33);P.slide_height=Inches(7.5);navy=RGBColor(0x14,0x2B,0x4D)
def slide(title,body="",img=None,img2=None,shot=None):
    s=P.slides.add_slide(P.slide_layouts[6])
    t=s.shapes.add_textbox(Inches(.6),Inches(.35),Inches(12),Inches(.9)).text_frame;t.text=title;t.paragraphs[0].font.size=Pt(32);t.paragraphs[0].font.bold=True;t.paragraphs[0].font.color.rgb=navy
    w=Inches(5.6) if (img or shot) else Inches(12)
    b=s.shapes.add_textbox(Inches(.6),Inches(1.5),w,Inches(5.5)).text_frame;b.word_wrap=True
    for i,l in enumerate(body.split("\n")):
        p=b.paragraphs[0] if i==0 else b.add_paragraph();p.text=l;p.font.size=Pt(20);p.space_after=Pt(10)
    if shot: s.shapes.add_picture(f"reports/screenshots/{shot}.png",Inches(6.3),Inches(1.3),height=Inches(5.9))
    for k,im in enumerate([x for x in (img,img2) if x]):
        s.shapes.add_picture(f"reports/figures/{im}.png",Inches(6.4 if not img2 else 6.4+k*3.4),Inches(1.5),width=Inches(6.4 if not img2 else 3.3))
r=lambda a,v:cmp.query(f"model=='{a}' and version=='{v}'").pr_auc.iloc[0]
slide("Hotel Cancellation Risk Manager","Booking-time cancellation prediction\nSupervised binary classification, Hotel Booking Demand dataset")
slide("Problem and users","Predict whether a booking will be canceled when it is made.\nUsers: hotel managers, reservation, revenue and customer service teams.\nSuccess targets: ROC-AUC 0.80, recall 0.70.")
slide("Dataset","Antonio, de Almeida and Nunes (2019), Data in Brief 22.\n119,390 rows, 32 columns, 2 Portuguese hotels, 2015 to 2017.\nArticle is CC BY 4.0; license of this CSV copy unverified.",img="target")
slide("Data cleaning","31,994 exact duplicates removed.\nInvalid rows (no guests, no nights, bad ADR) removed.\nagent and company: missing means 'None' category.\nOther outliers kept.")
slide("Leakage control","Excluded: reservation status and date, assigned room, booking changes, waiting list, special requests, parking, country.\nCountry is excluded: its recording time is undocumented and it adds 0.08 PR-AUC, so we cannot confirm it is booking-time information.")
slide("EDA finding 1: lead time","Cancellation rises from 8.5% (up to 7 days) to 39.8% (over 180 days).",img="dist_lead_time")
slide("EDA finding 2: deposit type","Non Refund bookings cancel 94.7% of the time; likely a recording artefact, not causal.",img="rate_deposit_type")
slide("EDA finding 3: market segment","Online TA 35.5%, Direct 14.9%, Corporate 12.2%.",img="rate_market_segment")
slide("Features and preprocessing","Engineered: total guests, total nights, weekend share, history flag (+0.002 PR-AUC, small).\nImputation, scaling and one-hot for LR; ordinal for both tree models.\nGrouped stratified split so identical rows never cross sets.")
slide("Encoding experiment","HGB: ordinal 0.6156, one-hot 0.6146, native 0.6156.\nNo difference; ordinal kept because SHAP is invalid with native categoricals.")
slide("Model comparison (CV PR-AUC)",f"Logistic Regression {r('LogisticRegression','baseline'):.3f} to {r('LogisticRegression','tuned'):.3f}\nRandom Forest {r('RandomForest','baseline'):.3f} to {r('RandomForest','tuned'):.3f}\nHistGradientBoosting {r('HistGradientBoosting','baseline'):.3f} to {r('HistGradientBoosting','tuned'):.3f}\nRF and HGB tuned are statistically tied; HGB chosen as the fastest.",img="model_comparison")
slide("Hyperparameter tuning","Randomized search, 8 candidates each, 3-fold grouped CV, scored by PR-AUC.\nSelected HGB: "+", ".join(f"{k[3:]}={v}" for k,v in m["params"].items()))
slide("Final test evaluation",f"Accuracy {T['accuracy']:.3f}, precision {T['precision']:.3f}, recall {T['recall']:.3f}\nF1 {T['f1']:.3f}, ROC-AUC {T['roc_auc']:.3f}, PR-AUC {T['pr_auc']:.3f}\nTest set used once.",img="roc_curve")
slide("Confusion matrix and errors","False negatives mean unsold rooms; false positives mean needless outreach.",img="confusion_matrix")
slide("Threshold and calibration",f"Threshold {m['threshold']:.2f} under a hypothetical 2:1 cost.\nRaw scores already calibrated (ECE 0.005); isotonic gave no gain.",img="threshold",img2="calibration_compare")
slide("Explainable AI","SHAP ranks lead time, market segment, agent, customer type and previous cancellations highest; permutation importance ranks lead time, previous cancellations, agent, deposit type, market segment.\nLocal SHAP explains each booking. Association, not causation.",img="shap_summary")
slide("Skewness, kurtosis and VIF","Count features such as previous cancellations, babies and adults are extremely skewed (skew 20 to 34) because most bookings have zero.\nLead time 1.42 and ADR 0.93 are moderately skewed.\nVIF on raw numeric inputs is at most "+f"{vifd.iloc[:,0].max():.2f}"+": no multicollinearity.\nDerived totals are perfectly collinear with their parts.",img="skewness")
slide("Error analysis",f"{es['false positives']} false alarms and {es['false negatives']} missed cancellations among {es['test rows']:,} test bookings.\nError rate near the threshold: {es['error rate near threshold']:.0%}, elsewhere {es['error rate elsewhere']:.0%}.\nShort lead times: most cancellations missed. Online TA: many false alarms.\nCost scenario (2:1) is hypothetical.",img="score_distribution")
slide("App: dashboard","Real screenshots of the running Streamlit app.\nDataset statistics, test performance and key charts.",shot="1_dashboard")
slide("App: booking form","10 dropdowns and 12 range-checked numeric inputs.\nInvalid or missing values produce clear error messages.",shot="2_booking_form")
slide("App: prediction result","Probability estimate, prediction at threshold 0.33 and risk band.\nBands: Low below 0.33, Medium 0.33 to 0.50, High 0.50 and above.",shot="3_prediction_result")
slide("App: explainability","Global SHAP summary and permutation importance; local contributions for the assessed booking.",shot="4_explainability")
slide("App: model performance","Comparison tables, curves, calibration, thresholds and error analysis.",shot="5_model_performance")
slide("Streamlit application","Five pages: Dashboard, Risk Prediction, Model Performance, Explainability, Dataset & Insights.\nValidated inputs, unknown categories handled, saved model loaded once.\nRun: streamlit run app.py")
slide("Limitations and conclusion","Two hotels, 2015 to 2017, random split, some fields may not be booking-time values.\nRecall target 0.70 met; ROC-AUC 0.80 narrowly missed (0.799).\nFuture: time-based validation, cost data from the hotel.")
P.save("presentation/project_presentation.pptx")
