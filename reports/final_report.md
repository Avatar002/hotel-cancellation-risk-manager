# Hotel Cancellation Risk Manager: Final Report

## Problem
Intended users: hotel managers, reservation teams, revenue management and customer service. Intended users: hotel managers, reservation teams, revenue management and customer service. Intended users: hotel managers, reservation teams, revenue management and customer service. Intended users: hotel managers, reservation teams, revenue management and customer service. Intended users: hotel managers, reservation teams, revenue management and customer service. Predict at booking time whether a reservation will be canceled (binary), for reservation and revenue teams. Success: test ROC-AUC ≥ 0.80 and recall ≥ 0.70.

## Result against success criteria
ROC-AUC 0.799 (target 0.80), recall 0.714 (target 0.70).

## Data
119,390 rows, 32 columns; target {0: 75166, 1: 44224}. See DATASET_INFO.md.
```
                                   count     mean     std      min      25%      50%     75%     max
is_canceled                     119390.0     0.37    0.48     0.00     0.00     0.00     1.0     1.0
lead_time                       119390.0   104.01  106.86     0.00    18.00    69.00   160.0   737.0
arrival_date_year               119390.0  2016.16    0.71  2015.00  2016.00  2016.00  2017.0  2017.0
arrival_date_week_number        119390.0    27.17   13.61     1.00    16.00    28.00    38.0    53.0
arrival_date_day_of_month       119390.0    15.80    8.78     1.00     8.00    16.00    23.0    31.0
stays_in_weekend_nights         119390.0     0.93    1.00     0.00     0.00     1.00     2.0    19.0
stays_in_week_nights            119390.0     2.50    1.91     0.00     1.00     2.00     3.0    50.0
adults                          119390.0     1.86    0.58     0.00     2.00     2.00     2.0    55.0
children                        119386.0     0.10    0.40     0.00     0.00     0.00     0.0    10.0
babies                          119390.0     0.01    0.10     0.00     0.00     0.00     0.0    10.0
is_repeated_guest               119390.0     0.03    0.18     0.00     0.00     0.00     0.0     1.0
previous_cancellations          119390.0     0.09    0.84     0.00     0.00     0.00     0.0    26.0
previous_bookings_not_canceled  119390.0     0.14    1.50     0.00     0.00     0.00     0.0    72.0
booking_changes                 119390.0     0.22    0.65     0.00     0.00     0.00     0.0    21.0
agent                           103050.0    86.69  110.77     1.00     9.00    14.00   229.0   535.0
company                           6797.0   189.27  131.66     6.00    62.00   179.00   270.0   543.0
days_in_waiting_list            119390.0     2.32   17.59     0.00     0.00     0.00     0.0   391.0
adr                             119390.0   101.83   50.54    -6.38    69.29    94.58   126.0  5400.0
required_car_parking_spaces     119390.0     0.06    0.25     0.00     0.00     0.00     0.0     8.0
total_of_special_requests       119390.0     0.57    0.79     0.00     0.00     0.00     1.0     5.0
```
```
hotel                                2
is_canceled                          2
lead_time                          479
arrival_date_year                    3
arrival_date_month                  12
arrival_date_week_number            53
arrival_date_day_of_month           31
stays_in_weekend_nights             17
stays_in_week_nights                35
adults                              14
children                             5
babies                               5
meal                                 5
country                            177
market_segment                       8
distribution_channel                 5
is_repeated_guest                    2
previous_cancellations              15
previous_bookings_not_canceled      73
reserved_room_type                  10
assigned_room_type                  12
booking_changes                     21
deposit_type                         3
agent                              333
company                            352
days_in_waiting_list               128
customer_type                        4
adr                               8879
required_car_parking_spaces          5
total_of_special_requests            6
reservation_status                   3
reservation_status_date            926
```


## Cleaning
```
          missing  percent
children        4     0.00
country       488     0.41
agent       16340    13.69
company    112593    94.31
```
agent/company: missing means no recorded agent or company, kept as category 'None'. children: 0. country is not used.

Exact duplicates removed: 31,994 (no booking ID, so some may be real group bookings). Cancellation rate before 0.370, after 0.275. Invalid rows (counts may overlap): {'zero guests': 166, 'zero nights': 651, 'negative or >=5000 ADR': 2}. Final rows: 86,637. Other outliers are plausible and retained.

## Leakage
Excluded: reservation_status and its date (outcome); assigned_room_type, booking_changes, days_in_waiting_list, total_of_special_requests, required_car_parking_spaces (accrue or change after booking); country (its recording time is not documented, and adding it raises PR-AUC by about 0.08, so it is excluded as a precaution); arrival_date_year (does not generalize). Caveat: adr, deposit_type, customer_type, agent and meal are extraction-time values and may differ from booking-time values.

## EDA findings
### Lead time
```
             mean   size
lead_time               
(-1, 7]     0.085  17855
(7, 30]     0.255  16234
(30, 90]    0.321  22633
(90, 180]   0.351  18190
(180, 800]  0.398  11725
```
Longer lead time goes with more cancellation (see table); it is a model input.
### Deposit type
```
               mean   size
deposit_type              
No Deposit    0.269  85493
Non Refund    0.947   1037
Refundable    0.243    107
```
Non Refund behaves very differently; this may reflect recording practice, so do not read it as causal.
### Market segment
```
                 mean   size
market_segment              
Aviation        0.198    222
Complementary   0.122    682
Corporate       0.122   4155
Direct          0.149  11652
Groups          0.272   4891
Offline TA/TO   0.149  13748
Online TA       0.355  51285
Undefined       1.000      2
```
Rates differ by channel, so segment is a model input.

## Features and preprocessing
Engineered: total_guests, total_nights, weekend_share, has_history. Mean imputation for numbers; scaling and one-hot for logistic regression; ordinal encoding for Random Forest and ordinal codes for HistGradientBoosting (see Additional experiments); unseen categories handled. Split: 80/20 stratified, grouped on identical feature rows.

## Models (3-fold CV on training data)
```
                  model   version  accuracy  precision  recall      f1  roc_auc  pr_auc  accuracy_std  precision_std  recall_std  f1_std  roc_auc_std  pr_auc_std   fit_s  predict_s  pr_auc_without_engineered
0    LogisticRegression  baseline    0.7562     0.6529  0.2544  0.3662   0.7586  0.5685        0.0015         0.0069      0.0033  0.0045       0.0017      0.0043  1.0210     0.1988                     0.5638
1    LogisticRegression     tuned    0.7561     0.6510  0.2561  0.3676   0.7585  0.5682        0.0013         0.0050      0.0044  0.0052       0.0016      0.0043  1.2832     0.2320                        NaN
2          RandomForest  baseline    0.7625     0.6048  0.4108  0.4892   0.7814  0.5975        0.0017         0.0067      0.0053  0.0020       0.0025      0.0051  4.9605     0.7479                     0.5998
3          RandomForest     tuned    0.7690     0.6512  0.3568  0.4609   0.7949  0.6182        0.0018         0.0100      0.0079  0.0051       0.0015      0.0036  4.2482     0.6236                        NaN
4  HistGradientBoosting  baseline    0.7647     0.6515  0.3233  0.4321   0.7913  0.6119        0.0011         0.0082      0.0057  0.0034       0.0014      0.0039  1.3792     0.3485                     0.6115
5  HistGradientBoosting     tuned    0.7674     0.6545  0.3411  0.4479   0.7943  0.6169        0.0019         0.0178      0.0164  0.0101       0.0014      0.0032  3.4826     0.7509                        NaN
```
Best parameters:
```
LogisticRegression                   {'m__class_weight': None, 'm__C': 3}
RandomForest            {'m__min_samples_leaf': 5, 'm__max_features': ...
HistGradientBoosting    {'m__min_samples_leaf': 50, 'm__max_leaf_nodes...
```


## Final model: HistGradientBoosting (tuned)
Selection rule: among models whose CV PR-AUC is within 0.005 (about one fold standard deviation) of the best, take the fastest to train. Threshold 0.33 from out-of-fold predictions, assuming a missed cancellation costs twice a false alarm.
```
accuracy     0.7350
precision    0.5154
recall       0.7142
f1           0.5987
roc_auc      0.7990
pr_auc       0.6262
brier        0.1516
```
```
TN    9309
FP    3221
FN    1371
TP    3426
```


## Error analysis
False negatives leave rooms unsold; false positives cause needless follow-up.
```
                lead_time    adr  total_nights
kind                                          
correct              77.2  103.0           3.6
false negative       72.7  103.6           3.5
false positive       96.4  126.0           3.8
```
```
                mean   size
segment                    
Aviation       0.212     33
Complementary  0.189    143
Corporate      0.113    844
Direct         0.124   2319
Groups         0.129    957
Offline TA/TO  0.114   2821
Online TA      0.365  10209
Undefined      1.000      1
```


## Reliability
Out-of-fold calibration gap 0.003; test Brier 0.152.

## Explainability
SHAP (global summary and local contributions) plus permutation importance. Neither shows causation; correlated features share or hide effects.
```
lead_time                         0.1028
previous_cancellations            0.0756
agent                             0.0661
deposit_type                      0.0622
market_segment                    0.0576
customer_type                     0.0433
adr                               0.0226
previous_bookings_not_canceled    0.0194
total_nights                      0.0156
meal                              0.0090
```


## Limitations and future work
Two Portuguese hotels, 2015–2017; random rather than time-based split; deduplication assumption. Next: time-based validation, calibration monitoring.

## References
Antonio, N., de Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. Data in Brief 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

## Figures
![target](figures/target.png)
![dist_lead_time](figures/dist_lead_time.png)
![dist_adr](figures/dist_adr.png)
![rate_deposit_type](figures/rate_deposit_type.png)
![rate_market_segment](figures/rate_market_segment.png)
![correlation](figures/correlation.png)
![model_comparison](figures/model_comparison.png)
![confusion_matrix](figures/confusion_matrix.png)
![roc_curve](figures/roc_curve.png)
![pr_curve](figures/pr_curve.png)
![calibration](figures/calibration.png)
![threshold](figures/threshold.png)
![importance](figures/importance.png)
![shap_summary](figures/shap_summary.png)

## Why machine learning
Cancellation depends on many interacting booking attributes (lead time, channel, agent, deposit terms, guest history), and the hotel keeps thousands of past bookings with known outcomes. A supervised classifier can learn these patterns from labeled history, whereas a fixed rule would capture only a few of them. The output is a risk estimate that supports, not replaces, staff judgement.

## Variable types and data quality

```
type
categorical             hotel, arrival_date_month, meal, market_segmen...
engineered numerical    total_guests, total_nights, weekend_share, has...
numerical               lead_time, arrival_date_week_number, arrival_d...
```


```
                           metric      before              after
                             rows 119390.0000              86637
                 exact duplicates  31994.0000                  0
             invalid rows removed         NaN                759
              rows after cleaning 119390.0000              86637
           cancellation rate: raw      0.3704                NaN
   cancellation rate: after dedup         NaN             0.2749
cancellation rate: after cleaning         NaN             0.2768
                    agent missing  16340.0000 11958 coded 'None'
                  company missing 112593.0000 81467 coded 'None'
                 children missing      4.0000  0 (filled with 0)
```

Duplicates change the cancellation rate from 0.370 to 0.275. ADR outliers above the IQR fence are plausible high-season rates and were kept; only negative or implausible (5000 or more) values were removed. Boxplots are in the distribution figures.

![Count plots of selected categorical variables](figures/count_plots.png)

Rare categories (below 1% of rows):

```
              column  categories  categories_below_1pct  rows_in_those_categories_pct
               hotel           2                      0                          0.00
  arrival_date_month          12                      0                          0.00
                meal           5                      2                          0.97
      market_segment           8                      3                          1.05
distribution_channel           5                      2                          0.21
  reserved_room_type           9                      2                          0.69
        deposit_type           3                      1                          0.12
               agent         334                    322                         18.42
             company         348                    347                          5.97
       customer_type           4                      1                          0.62
```

Rare categories matter mainly for agent and company, which have hundreds of codes. In preprocessing, categories seen fewer than 100 times are grouped, and unseen categories are handled safely.

## Skewness, kurtosis and VIF

```
                                skewness  excess_kurtosis
previous_cancellations             34.23          1714.97
babies                             21.16          1204.82
adults                             20.48          1395.47
previous_bookings_not_canceled     20.43           577.24
total_guests                       10.58           528.65
children                            3.45            12.89
total_nights                        2.98            24.04
stays_in_week_nights                2.60            20.36
lead_time                           1.42             2.08
stays_in_weekend_nights             1.34             7.10
weekend_share                       1.04             0.61
adr                                 0.93             1.58
arrival_date_week_number            0.02            -0.95
arrival_date_day_of_month          -0.00            -1.20
```

The count features previous_cancellations, babies, adults and previous_bookings_not_canceled are extremely skewed (skewness 20 to 34) with very heavy tails, because almost all bookings have zero. Lead time (1.42) and ADR (0.93) are moderately skewed. Arrival week and day are roughly symmetric. Tree models are unaffected by monotone transformations. For Logistic Regression, log1p on the skewed features changed CV PR-AUC as follows:

```
                                                                                                                                                                                              setting     CV PR-AUC
Logistic Regression, raw skewed features ['previous_cancellations', 'babies', 'adults', 'previous_bookings_not_canceled', 'children', 'stays_in_week_nights', 'lead_time', 'stays_in_weekend_nights'] 0.5685±0.0043
                                                                                                                                                         Logistic Regression, log1p on those features 0.5881±0.0037
```

The transformation helps the linear model, but it stays well below the tree models, and it was not needed for the selected model, so the final pipeline applies no transformation.

![Most skewed features before and after log1p](figures/skewness.png)

Variance inflation factors were computed with a linear regression of each feature on the others, only for continuous and count inputs. Binary flags and categorical variables were excluded because VIF measures linear dependence among numeric predictors, and one-hot dummies produce misleading values. Missing values were median-filled and constant columns dropped.

```
                               VIF raw numeric inputs VIF with derived features
stays_in_week_nights                             1.51            perfect (>1e6)
stays_in_weekend_nights                          1.44            perfect (>1e6)
adr                                              1.25                      1.25
previous_bookings_not_canceled                   1.21                      1.21
previous_cancellations                           1.18                      1.18
children                                         1.15            perfect (>1e6)
lead_time                                        1.15                      1.15
adults                                           1.11            perfect (>1e6)
arrival_date_week_number                         1.03                      1.03
arrival_date_day_of_month                        1.01                      1.01
babies                                           1.00            perfect (>1e6)
total_nights                                        –            perfect (>1e6)
total_guests                                        –            perfect (>1e6)
weekend_share                                       –                      3.95
```

For the raw numeric inputs the largest VIF is 1.51, far below the usual warning levels of 5 to 10, so there is no problematic multicollinearity. The derived totals (total_nights, total_guests) are exact sums of other columns, so their VIF is effectively infinite (shown as perfect collinearity). This does not harm tree models, and Logistic Regression uses L2 regularization, but it is the reason derived totals should not be added to an unregularized linear model.

## Model comparison with variability (3-fold grouped CV, mean±std)

```
               model  version    accuracy   precision      recall
  LogisticRegression baseline 0.756±0.002 0.653±0.007 0.254±0.003
  LogisticRegression    tuned 0.756±0.001 0.651±0.005 0.256±0.004
        RandomForest baseline 0.763±0.002 0.605±0.007 0.411±0.005
        RandomForest    tuned 0.769±0.002 0.651±0.010 0.357±0.008
HistGradientBoosting baseline 0.765±0.001 0.652±0.008 0.323±0.006
HistGradientBoosting    tuned 0.767±0.002 0.654±0.018 0.341±0.016
```


```
               model  version          f1     roc_auc      pr_auc
  LogisticRegression baseline 0.366±0.004 0.759±0.002 0.568±0.004
  LogisticRegression    tuned 0.368±0.005 0.759±0.002 0.568±0.004
        RandomForest baseline 0.489±0.002 0.781±0.002 0.597±0.005
        RandomForest    tuned 0.461±0.005 0.795±0.001 0.618±0.004
HistGradientBoosting baseline 0.432±0.003 0.791±0.001 0.612±0.004
HistGradientBoosting    tuned 0.448±0.010 0.794±0.001 0.617±0.003
```

Tuned Random Forest (PR-AUC 0.6182±0.0036) and tuned HistGradientBoosting (0.6169±0.0032) differ by 0.0013, less than one standard deviation, so they are statistically tied and neither is claimed better. HistGradientBoosting was chosen because it trains fastest (3.5s against 4.2s per fit). Logistic Regression is clearly weaker, and tuning barely changes it. Tuning gave small gains for HistGradientBoosting and a clear gain for Random Forest (0.5975 to 0.6182). Each search tried 8 randomized candidates on the same folds, scored by PR-AUC.

## Extended error analysis (test set, threshold 0.33)
Confusion matrix: of 17,327 test bookings the model raised 3,221 false alarms (predicted canceled, was kept) and missed 1,371 cancellations. Precision 0.515 means about half of the alerts are real cancellations; recall 0.714 means the model finds about 71% of cancellations. F1 0.599, ROC-AUC 0.799, PR-AUC 0.626 and Brier score 0.152 complete the picture. The threshold is the score above which a booking is flagged; it sits below 0.50 because, under the assumed scenario in which a missed cancellation costs twice a false alarm, flagging more bookings is cheaper. This 2:1 ratio is a hypothetical business scenario, not a verified hotel cost; the cost curve is in the threshold figure.

![Score distribution on the test set](figures/score_distribution.png)

Difficult examples: 1,310 bookings score within 0.05 of the threshold, and the error rate there is 51.8% against 24.4% elsewhere. Confident mistakes exist as well: 548 of the missed cancellations scored below 0.15, and 52 false alarms scored above 0.70.

```
  group         value       n  cancel_rate  error_rate  FP_rate  FN_rate
   lead       (-1, 7]  3575.0        0.089       0.084    0.004    0.906
   lead       (7, 30]  3342.0        0.254       0.284    0.250    0.383
   lead      (30, 90]  4373.0        0.324       0.342    0.396    0.231
   lead     (90, 180]  3655.0        0.352       0.342    0.413    0.211
   lead    (180, 800]  2382.0        0.388       0.251    0.301    0.171
deposit    No Deposit 17083.0        0.268       0.268    0.257    0.299
deposit    Non Refund   225.0        0.942       0.049    0.692    0.009
deposit    Refundable    19.0        0.368       0.053    0.000    0.143
segment      Aviation    33.0        0.273       0.212    0.000    0.778
segment Complementary   143.0        0.182       0.189    0.017    0.962
segment     Corporate   844.0        0.133       0.113    0.018    0.732
segment        Direct  2319.0        0.130       0.124    0.012    0.874
segment        Groups   957.0        0.283       0.129    0.016    0.413
segment Offline TA/TO  2821.0        0.152       0.114    0.002    0.741
segment     Online TA 10209.0        0.357       0.365    0.483    0.154
segment     Undefined     1.0        1.000       1.000    0.000    1.000
  hotel    City Hotel 10665.0        0.303       0.295    0.316    0.246
  hotel  Resort Hotel  6662.0        0.235       0.218    0.171    0.368
```

Observations from the table: cancellations with lead time up to 7 days are rare (8.9%) and 91% of them are missed. Online TA bookings have a 48% false-alarm rate among bookings that were kept, because their cancellation base rate is high (35.7%); Direct, Corporate and Offline TA bookings have the opposite pattern, with 87%, 73% and 74% of cancellations missed. Non Refund bookings (n=225) are too few to draw firm conclusions. Possible reasons, offered as hypotheses rather than proven causes: the model sees only booking-time attributes, so cancellations caused by later events cannot be predicted; short-lead cancellations are rare and have few distinctive features; and a channel or agent code can act as a proxy for typical behaviour, which pushes whole segments up or down.

Practical implications: a false alarm may trigger an unnecessary reconfirmation call or a more cautious overbooking decision, which costs staff time and could annoy a guest who would have stayed. A missed cancellation leaves a room unsold at short notice. Alerts should therefore support staff judgement and not trigger automatic action.

## Application Description and Implementation
**Purpose.** The Hotel Cancellation Risk Manager is a local Streamlit web application that lets reservation and revenue teams estimate how likely a new booking is to be canceled and see which factors drive the estimate.

**Pages.** Dashboard (booking counts, raw cancellation rate of 37.0%, test ROC-AUC and recall, charts); Risk Prediction (the booking form); Model Performance (comparison tables, ROC, precision-recall, calibration and threshold figures, error analysis); Explainability (global SHAP summary and permutation importance, plus a local explanation of the last assessed booking); Dataset & Insights (provenance, cleaning summary and EDA figures).

**Entering a booking.** The form has 10 dropdowns, filled with the categories seen in training, and 12 numeric fields with minimum and maximum values (for example lead time 0 to 737, adults 0 to 10). Derived features (total guests, total nights, weekend share, history flag) are computed automatically.

**Validation and errors.** Before prediction the app checks that no field is missing, that numbers are numeric and inside their ranges, that there is at least one guest and one night, and that the arrival day exists in the chosen month (for example, no 31 February). Problems are shown as plain error messages and no prediction is made. If a category was not seen in training, the saved pipeline encodes it as unknown instead of failing; this is covered by an automated test.

**Prediction.** The app loads the saved fitted pipeline (models/best_model.joblib) once. The same pipeline contains the imputers, encoders and the HistGradientBoosting model, so the form data pass through exactly the preprocessing used in training. The model's predicted probability is shown as "Risk probability (estimate)". The label is justified because the out-of-fold calibration error was 0.003, below the 0.03 limit set in the code. The prediction is "Likely to cancel" when the probability reaches the selected threshold of 0.33. The risk band is Low below the threshold, Medium from the threshold up to 0.50, and High at 0.50 and above.

**Interpreting results.** A probability of 36% means that about 36 of 100 similar historical bookings were canceled, not that this booking will be. Results support decisions and are not guarantees. The local explanation lists the features that raised or lowered the score (SHAP values in log-odds); these describe the model's behaviour, not causes of cancellation.

**Launching locally.** After installing the requirements, run `streamlit run app.py` from the project folder (full PowerShell commands are in the README).

![Dashboard](screenshots/1_dashboard.png){width=90%}

*Figure: Dashboard with dataset statistics, test performance and key charts.*

![Booking form](screenshots/2_booking_form.png){width=90%}

*Figure: Booking input form with dropdowns and range-checked numeric fields.*

![Prediction result](screenshots/3_prediction_result.png){width=90%}

*Figure: A successful prediction showing probability estimate, predicted class and risk band.*

![Explainability page](screenshots/4_explainability.png){width=90%}

*Figure: Global SHAP summary, permutation importance and local contributions for the assessed booking.*

![Model performance page](screenshots/5_model_performance.png){width=90%}

*Figure: Model comparison tables, curves and threshold trade-offs.*


## Additional experiments (5-fold grouped CV on the training split, mean±std)

### Categorical encoding

```
model encoding        PR-AUC       ROC-AUC  fit_s
   LR   onehot 0.5668±0.0054 0.7565±0.0034    0.9
```


```
model encoding        PR-AUC       ROC-AUC  fit_s
   RF  ordinal 0.5994±0.0052 0.7840±0.0048    5.7
   RF   onehot 0.5881±0.0058 0.7783±0.0040    6.2
```


```
model encoding        PR-AUC       ROC-AUC  fit_s
  HGB  ordinal 0.6156±0.0035 0.7936±0.0026    1.4
  HGB   onehot 0.6146±0.0038 0.7934±0.0023    3.8
  HGB   native 0.6156±0.0051 0.7946±0.0027    1.3
```

Ordinal codes impose an arbitrary order on categories such as agent or market segment. For HistGradientBoosting, ordinal, one-hot and native categorical handling tie within one standard deviation, and one-hot is slower. Ordinal codes were kept because SHAP's tree explainer is not valid with native categorical splits (we measured an additivity error of 4.9 log-odds), and explanations are a requirement. For Random Forest, one-hot was slightly worse and slower. Trees can split ordinal codes repeatedly, which limits the harm of the arbitrary order.

### Duplicates

```
                             setting        PR-AUC       ROC-AUC  fit_s
     deduplicated, grouped CV (used) 0.6156±0.0035 0.7936±0.0026    1.4
         duplicates kept, grouped CV 0.8242±0.0037 0.8553±0.0030    1.6
duplicates kept, plain stratified CV 0.8424±0.0018 0.8746±0.0019    1.7
```

Removing 31,994 exact duplicates lowers the apparent score sharply. Repeated rows over-weight a few very common booking patterns, which makes the task look easier. A plain stratified CV on the raw data is higher still because identical rows land on both sides of a split. Results on the raw data are therefore inflated, and deduplication is retained. Caveat: with no booking ID, some duplicates could be genuine bookings, such as group reservations made together.

### Country

```
               setting        PR-AUC       ROC-AUC  fit_s
without country (used) 0.6156±0.0035 0.7936±0.0026    1.3
          with country 0.6978±0.0019 0.8598±0.0026    1.5
```

Adding country raises PR-AUC by about 0.08, a large jump for one field. The dataset documentation we reviewed does not say when country is recorded, so we cannot confirm that it is known at booking time, and we make no claim about why the gain appears. Excluding it is a precaution: if a hotel confirms that country is captured when the booking is made, it could be added and re-evaluated.

### Engineered features

```
          setting        PR-AUC       ROC-AUC  fit_s
engineered (used) 0.6156±0.0035 0.7936±0.0026    1.3
    original only 0.6133±0.0038 0.7925±0.0027    1.3
```

The engineered features add only about 0.002 PR-AUC, which is within one standard deviation, so their benefit is small. They are kept as cheap and interpretable.

### Model stability across folds

```
       LR  RF default  HGB default  HGB tuned
0  0.5715      0.6077       0.6206     0.6218
1  0.5632      0.5985       0.6101     0.6113
2  0.5653      0.5912       0.6148     0.6157
3  0.5745      0.6001       0.6177     0.6243
4  0.5596      0.5993       0.6148     0.6153
```

Tuned HistGradientBoosting beats default Random Forest in 5 of 5 folds (mean paired difference 0.018, std 0.006). In the tuning comparison, tuned Random Forest (PR-AUC 0.6182) and tuned HistGradientBoosting (0.6169) differ by less than one standard deviation, so we do not claim either is better. HistGradientBoosting was selected under the stated rule because it trains fastest. All three searches used 8 randomized candidates with the same folds.

### Calibration

```
                version  Brier    ECE  PR-AUC
                    raw 0.1531 0.0053  0.6174
isotonic (cross-fitted) 0.1532 0.0048  0.6161
```

![](figures/calibration_compare.png)

Raw out-of-fold scores are already well calibrated (ECE about 0.005), and isotonic calibration did not improve Brier score or ECE, so no calibration step is applied and the app shows the output as an estimated probability.

### Threshold comparison (hypothetical cost: a missed cancellation costs 2 and a false alarm costs 1)

```
 threshold  precision  recall    F1    FP    FN  cost(2*FN+FP)
      0.20      0.454   0.816 0.583 18857  3521          25899
      0.25      0.486   0.765 0.594 15541  4500          24541
      0.30      0.503   0.733 0.597 13891  5114          24119
      0.33      0.512   0.714 0.596 13070  5492          24054
      0.40      0.545   0.622 0.581  9970  7257          24484
      0.50      0.660   0.336 0.446  3317 12738          28793
      0.60      0.790   0.181 0.295   921 15713          32347
```

The cost curve is flat between 0.30 and 0.40. The deployed threshold of 0.33 is the minimum on 3-fold out-of-fold predictions. The cost assumption is hypothetical, not measured.

## Conclusion
A booking-time model using HistGradientBoosting reaches test ROC-AUC 0.799, PR-AUC 0.626, recall 0.714 and precision 0.515 at threshold 0.33. It meets the recall 0.70 target and narrowly misses the ROC-AUC 0.80 target. Lead time, previous cancellations, agent, deposit type and market segment matter most by permutation importance. These are associations, not causes. Removing leakage-prone fields and duplicates lowers scores but gives a more honest estimate. Limitations: two Portuguese hotels from 2015 to 2017, a random rather than time-based split, and unverifiable booking-time status of some fields.