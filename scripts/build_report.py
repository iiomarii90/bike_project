"""Build reports/Technical_Report.pdf from the saved results and figures."""
import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; F = ROOT / "reports" / "figures"
fd = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", fd + "DejaVuSans.ttf")); pdfmetrics.registerFont(TTFont("DV-B", fd + "DejaVuSans-Bold.ttf")); pdfmetrics.registerFont(TTFont("DV-I", fd + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=ss["Normal"], fontName="DV", fontSize=9, leading=12.5, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=BODY, fontName="DV-B", fontSize=15, leading=19, spaceBefore=8, spaceAfter=7, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", parent=BODY, fontName="DV-B", fontSize=11, leading=14, spaceBefore=7, spaceAfter=4, textColor=colors.HexColor("#2B5A8C"))
CAP = ParagraphStyle("c", parent=BODY, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7, leading=8.5, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DV-B")
story = []
P = lambda t, s=BODY: story.append(Paragraph(t, s))
def bullets(items): [story.append(Paragraph("•&nbsp;&nbsp;" + i, ParagraphStyle("bl", parent=BODY, leftIndent=12, firstLineIndent=-9, spaceAfter=2))) for i in items]
def fig(name, caption, w=16.5):
    p = F / f"{name}.png"
    if not p.exists(): return
    iw, ih = PILImage.open(p).size; width = min(w, 16.8) * cm; h = width * ih / iw
    if h > 11 * cm: width, h = width * 11 * cm / h, 11 * cm
    story.append(KeepTogether([Image(str(p), width=width, height=h), Paragraph(caption, CAP), Spacer(1, 6)]))
def table(df, caption=None, fmt=3, widths=None):
    df = df.copy()
    rows = [[Paragraph(str(c), CELLB) for c in df.columns]]
    for _, r in df.iterrows():
        rows.append([Paragraph(f"{v:.{fmt}f}" if isinstance(v, float) else str(v), CELL) for v in r])
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")), ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story.append(t)
    if caption: story.append(Paragraph(caption, CAP))
    story.append(Spacer(1, 7))
rd = lambda n: pd.read_csv(R / n)
rj = lambda n: json.load(open(R / n))
audit, ins = rj("audit.json"), rj("eda_insights.json")

# ================================================================================ cover
story += [Spacer(1, 2 * cm), Paragraph("Benha National University", ParagraphStyle("u", parent=H1, fontSize=22, leading=26, alignment=TA_CENTER)),
          Paragraph("Faculty of Computer Science — El Obour Campus", ParagraphStyle("f", parent=BODY, fontSize=13, alignment=TA_CENTER, leading=17)),
          Paragraph("Course: Advanced Machine Learning", ParagraphStyle("c1", parent=BODY, fontSize=12, alignment=TA_CENTER, leading=16)), Spacer(1, 1.5 * cm),
          Paragraph("Technical Report", ParagraphStyle("t0", parent=BODY, fontSize=12, alignment=TA_CENTER, textColor=colors.grey)),
          Paragraph("Bike Sharing Demand: An End-to-End Machine Learning System", ParagraphStyle("t", parent=H1, fontSize=20, leading=25, alignment=TA_CENTER)),
          Paragraph("From raw data to deployment — regression, classification and clustering", ParagraphStyle("t2", parent=BODY, fontSize=11, alignment=TA_CENTER)), Spacer(1, 1.5 * cm)]
tm = [[Paragraph(x, CELLB) for x in ["#", "Student name", "Section", "Student ID"]]] + [[Paragraph(str(i), CELL), Paragraph("[fill in]", CELL), Paragraph("[fill in]", CELL), Paragraph("[fill in]", CELL)] for i in range(1, 6)]
t = Table(tm, colWidths=[1 * cm, 8 * cm, 3 * cm, 4 * cm], rowHeights=[0.8 * cm] * 6)
t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")), ("GRID", (0, 0), (-1, -1), .5, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
story += [Paragraph("Team members", ParagraphStyle("tm", parent=H2, alignment=TA_CENTER)), t, Spacer(1, 1 * cm), Paragraph("Submission: Phase 2 (final) · December 2026", ParagraphStyle("d", parent=BODY, alignment=TA_CENTER, textColor=colors.grey)), PageBreak()]

# ================================================================================ 1 problem & data
P("1. Problem and data", H1)
P("<b>Problem.</b> Bike-sharing operators must place the right number of bikes at the right time: too few bikes lose trips, too many tie up capital and rebalancing effort. "
  "The system predicts, from the <i>calendar and the weather forecast</i>, (i) the number of rentals in an hour (regression), (ii) whether the hour is a <b>high-demand</b> hour (classification) and "
  "(iii) the operating-context cluster of the hour (clustering). <b>Intended users:</b> fleet/rebalancing managers and city transport planners, through a non-programmer Streamlit interface.")
P("<b>Dataset.</b> Kaggle <i>Bike Sharing Demand</i> (<font name='DV-I'>train.csv</font>): Capital Bikeshare (Washington D.C.) hourly rentals 2011–2012 joined with weather "
  "(original research dataset: Fanaee-T &amp; Gama, UCI ML Repository, CC BY 4.0). Public data, no confidential information; the Kaggle competition rules apply to redistribution. "
  f"Size: {audit['rows_raw']:,} rows × {audit['cols_raw']} columns (requirement ≥ 10,000 × 10); numerical (temp, atemp, humidity, windspeed, counts) and categorical-coded variables (season, weather, holiday, workingday).")
table(pd.DataFrame([["datetime", "hourly timestamp"], ["season / weather", "1–4 category codes (weather 4 = heavy rain/snow, 1 row)"], ["holiday / workingday", "binary flags"], ["temp / atemp", "temperature and feels-like temperature (°C)"],
                    ["humidity / windspeed", "relative humidity (%), wind speed"], ["casual, registered, count", "rentals by non-members / members / total (count = regression target)"]], columns=["Column", "Meaning"]), "Table 1 — Feature meanings", widths=[4.5 * cm, 12 * cm])
thr = rj("cls_thresholds.json")["high_demand_threshold_count"]
table(pd.DataFrame([["Regression", "count", "total rentals in the hour"], ["Classification", "high_demand", f"1 if count ≥ {thr:.0f} (75th percentile of the development set); dev positives {audit['dev_positive_rate']:.1%}, test positives {audit['test_positive_rate']:.1%}"],
                    ["Clustering", "none", "time + weather context only; count/casual/registered/class excluded from the inputs"]], columns=["Task", "Target", "Definition"]), "Table 2 — Targets", widths=[3 * cm, 3 * cm, 10.5 * cm])
P("<b>Prediction time and available features.</b> Predictions are made ahead of the hour: the date/time, season, holiday, working day and the weather forecast (weather type, temp, atemp, humidity, windspeed) are available. "
  "<b>casual</b> and <b>registered</b> are only known after the hour and sum exactly to <i>count</i> (max |difference| = 0), so they are removed to prevent target leakage. The class threshold is learned on the development set only.")
P("<b>Limitations.</b> One city and two years; only days 1–19 of each month are labelled (no usable lags); weather is observed rather than forecast; demand grew in 2012, so the later test period contains more high-demand hours than the training period.")

# ================================================================================ 2 preprocessing
P("2. Preprocessing, EDA and methods", H1)
P("2.1 Data audit", H2)
P(f"No explicit missing cells and no duplicated rows were found, but the file contains <b>hidden quality problems</b>: windspeed = 0 in {audit['windspeed_zero']:,} rows although the smallest real reading is {audit['windspeed_min_nonzero']} "
  f"(a missing-value code / sensor floor); humidity = 0 in {audit['humidity_zero']} rows, all on {audit['humidity_zero_dates'][0]} (sensor failure); one weather = 4 record (very rare but valid). "
  "Season and working-day codes are consistent with the dates (0 mismatches). Hidden-missing values are treated as missing and imputed; rows are kept.")
fig("audit_hidden_missing", "Figure 1 — Hidden missing values: windspeed spike at 0, humidity zeros, monthly share of zero wind.")
table(rd("size_log.csv"), "Table 3 — Dataset size and quality log through preprocessing", fmt=0, widths=[6 * cm, 1.5 * cm, 1.6 * cm, 7.4 * cm])
P("2.2 Outliers, scaling and feature engineering", H2)
P("IQR fences and |Z| > 3 were computed for the main numeric columns (notebook 01). The IQR outliers of <i>count</i> are predominantly working-day rush hours: they are valid extreme observations and are <b>not removed</b> by default (experiment E02 verifies this decision).")
table(rd("outliers.csv"), "Table 4 — IQR and Z-score outlier counts (development set)")
fig("before_after_windspeed", "Figure 2 — windspeed before and after median / KNN imputation."); fig("before_after_scaling", "Figure 3 — Original units vs standardisation vs min-max scaling.")
P("<b>Reproducible pipeline.</b> Every model is one scikit-learn <i>Pipeline</i>: <font name='DV-I'>DataCleaner → FeatureEngineer → ColumnTransformer (impute + scale numeric, impute + one-hot categorical) → [PCA / SelectKBest] → estimator</font>. "
  "All learned statistics (imputation values, scaler parameters, encoder categories) are fitted on the training fold only and saved with the model, so inference re-uses them unchanged. New features: hour, month, day-of-week, year indicator, weekend flag, "
  "rush-hour flag (working day, 07–09 and 16–19 h), cyclic hour/month encodings, feels-like difference, temperature × humidity interaction and a windspeed-missing flag (67 columns after encoding).")
fig("feature_selection", "Figure 4 — Feature selection: mutual information and random-forest importance."); fig("pca_variance", "Figure 5 — PCA explained variance (32 components keep 95 % of 67 columns).", w=9)
P("2.3 Exploratory data analysis — 12 analytical questions", H2)
P("Q1 monthly demand by year (line) · Q2 registered vs casual (area) · Q3 demand distribution (histogram) · Q4 hourly profile by day type (line) · Q5 season (bar) · Q6 share by weather (pie) · Q7 weather effect (box) · "
  "Q8 temperature vs demand (scatter) · Q9 hour × temperature band (bubble) · Q10 correlations · Q11 working vs non-working days (box) · Q12 casual vs registered by hour. Interactive Plotly versions are in notebook 01; the figures below are static copies.")
for n, c in [("eda_q01_line", "Q1 — Monthly rentals by year (line)"), ("eda_q02_area", "Q2 — Registered vs casual rentals (area)"), ("eda_q03_hist", "Q3 — Distribution of hourly rentals (histogram)"), ("eda_q04_hour_line", "Q4 — Hourly profile (line)"),
             ("eda_q05_bar_season", "Q5 — Season (bar)"), ("eda_q06_pie_weather", "Q6 — Rentals by weather (pie)"), ("eda_q07_box_weather", "Q7 — Weather (box)"), ("eda_q08_scatter_temp", "Q8 — Temperature (scatter)"),
             ("eda_q09_bubble", "Q9 — Hour × temperature band (bubble)"), ("eda_q10_corr", "Q10 — Correlation heatmap"), ("eda_q11_box_daytype", "Q11 — Working vs non-working days (box)"), ("eda_q12_segments", "Q12 — Casual vs registered by hour")]:
    fig(n, c, w=11 if n in ("eda_q06_pie_weather", "eda_q10_corr", "eda_q11_box_daytype", "eda_q08_scatter_temp", "eda_q05_bar_season") else 13)
P("<b>Actionable insights.</b>")
bullets([f"Working-day demand peaks at 08:00 and 17:00–18:00 (mean ≈ {ins['peak_workday_mean']:.0f} rentals/h at the evening peak); weekends show a single 13–15 h hump → dispatch bikes before 07:00 and 16:00 on working days.",
         f"Average hourly demand in 2012 (Jan–Aug) is {ins['yoy_growth_pct']:.0f} % higher than in 2011 → a year effect must be modelled and models re-trained regularly.",
         f"Summer ({ins['season_mean']['Summer (Apr-Jun)']:.0f}) and Fall ({ins['season_mean']['Fall (Jul-Sep)']:.0f}) have the highest mean demand, Spring the lowest ({ins['season_mean']['Spring (Jan-Mar)']:.0f} rentals/h).",
         f"Light rain/snow cuts hourly demand by ≈ {ins['rain_drop_pct']:.0f} % versus clear weather → use forecasts to schedule maintenance on bad-weather hours.",
         f"Registered members make {ins['registered_share_pct']:.0f} % of rentals and create the sharp commute peaks; casual riders show a broad afternoon plateau → target casual riders with off-peak promotions.",
         "temp and atemp are almost collinear (r ≈ 0.99) → regularisation, selection or PCA for linear models; windspeed = 0 and humidity = 0 are sensor artefacts, never real observations."])
P("2.4 Methods and evaluation protocol", H2)
P("<b>Splits.</b> The last 20 % of the timeline (2012-08-04 → 2012-12-19; 2,207 rows) is an <b>independent test set</b> used once for final evaluation; the first 80 % (8,679 rows) is the development set. "
  "Model selection uses <b>5-fold cross-validation on the development set</b> with day-level groups (all hours of a day stay together; GroupKFold for regression, StratifiedGroupKFold for classification), "
  "identical folds for every model of a task; tuning with GridSearchCV / RandomizedSearchCV on the same folds (scoring: RMSE for regression, F1 for classification). Seed 42. "
  "Metrics: MAE, MSE, RMSE, R² (regression); accuracy, precision, recall, F1, specificity and ROC-AUC (binary classification, so no multi-class averaging is needed; scores refer to the high-demand class); silhouette, Davies–Bouldin and Calinski–Harabasz (clustering). "
  "Training time, inference time, model size and convergence are reported.")

# ================================================================================ 3 models/results
P("3. Experiments and results", H1)
P("3.1 Regression", H2)
P("<b>Linear regression</b> minimises the residual sum of squares Σ(yᵢ − xᵢᵀβ)²; the residuals are heteroscedastic and 938 out-of-fold predictions are negative, because demand is skewed and non-negative. "
  "A log1p target removes negative predictions but does not close the gap to non-linear models. Errors concentrate at the commute peak hours. <b>Decision trees</b> over-fit with depth (train RMSE falls while CV RMSE rises again) and cost-complexity pruning / "
  "min-samples-leaf regularise them. <b>AdaBoost</b> re-weights hard samples; its performance depends strongly on learning rate and base-tree depth (default settings were worse than a single tuned tree; tuned AdaBoost is clearly better).")
for n, c in [("reg_linear_diagnostics", "Figure — Linear regression: predicted vs actual, residuals and residual histogram (out-of-fold; raw and log1p target)"), ("reg_linear_error_by_hour", "Figure — Linear regression MAE by hour"),
             ("reg_tree_depth", "Figure — Regression tree: depth vs error (over-fitting)"), ("reg_tree_visual", "Figure — Representative regression tree (depth 3)"), ("reg_adaboost_grid", "Figure — AdaBoost regressor: n_estimators × learning_rate")]: fig(n, c)
P("<b>Advanced extension (mandatory):</b> <b>Random Forest</b> (bagging of de-correlated deep trees: variance reduction) and <b>XGBoost</b> (gradient-boosted trees with shrinkage, regularisation and second-order gradients) are compared under identical folds and a similar tuning budget.")
t = rd("reg_cv_default_vs_tuned.csv")[["setting", "MAE", "RMSE", "R2", "RMSE (±std)", "fit_time_s"]]; table(t, "Table 5 — Regression: 5-fold CV, default vs tuned (E06)")
t = rd("reg_test_results.csv"); table(t[["model", "MAE", "MSE", "RMSE", "R2", "fit_time_s", "inference_ms_per_1000", "size_KB"]], "Table 6 — Regression: independent test set (inference time in ms per 1,000 rows; fit time = mean per CV fold)", fmt=3)
fig("reg_test_pred_vs_actual", "Figure — Test set: predicted vs actual for all models"); fig("reg_test_residuals", "Figure — Test residuals of the best model"); fig("reg_convergence", "Figure — Convergence: AdaBoost and XGBoost")
P("3.2 Classification", H2)
P("<b>Logistic regression</b> models P(high demand|x) = σ(β₀ + βᵀx) by minimising the log-loss; the 0.5 decision threshold is a business choice — missing a high-demand hour (FN) is costlier than an unnecessary rebalancing (FP), so the application lets the user move the threshold. "
  "Class imbalance (25 % positives) was studied: <i>class_weight='balanced'</i> raised recall (logistic 0.81 → 0.93, tree 0.86 → 0.92) at the price of precision, with almost unchanged F1.")
table(rd("cls_imbalance.csv")[["setting", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]], "Table 7 — Class-imbalance handling (5-fold CV)")
for n, c in [("cls_logreg_diagnostics", "Figure — Logistic regression: probabilities, ROC, confusion matrix, threshold sweep (out-of-fold)"), ("cls_tree_depth", "Figure — Classification tree depth vs F1"), ("cls_tree_visual", "Figure — Representative classification tree"), ("cls_adaboost_grid", "Figure — AdaBoost classifier grid")]: fig(n, c)
table(rd("cls_cv_default_vs_tuned.csv")[["setting", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC"]], "Table 8 — Classification: 5-fold CV, default vs tuned (E06)")
t = rd("cls_test_results.csv"); table(t[["model", "threshold", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC", "size_KB"]], "Table 9 — Classification: independent test set (threshold 0.5 and dev-F1-optimal threshold)")
fig("cls_test_roc_confusion", "Figure — Test ROC curves and confusion matrix"); fig("cls_test_confusions", "Figure — Test confusion matrices of all models"); fig("cls_test_threshold", "Figure — Test threshold trade-off")
P("<b>Distribution shift.</b> The test period has 43 % high-demand hours versus 25 % in development. Tree-based models trained on the lower-demand period under-predict the extra high-demand hours (recall 0.77–0.87), whereas logistic regression, which extrapolates the trend, "
  "has high recall (0.97) but lower precision. This is a limitation of an absolute-count threshold in a growing system; see the drift analysis (Section 5).")
P("3.3 Clustering", H2)
fc = rj("cluster_final.json")
P(f"Inputs: hour and month (cyclic), temp, humidity, windspeed, workingday, weather — <b>no targets or labels</b>. k was selected with elbow, silhouette, Davies–Bouldin and Calinski–Harabasz curves over k = 2…10 and is not tied to the number of classes: k = 2 is a trivial day/night split, so the best silhouette among k ≥ 3 was chosen (k = {fc['k']}). "
  f"Final K-Means++ (n_init = 20): silhouette {fc['Silhouette']:.3f}, Davies–Bouldin {fc['Davies_Bouldin']:.2f}, Calinski–Harabasz {fc['Calinski_Harabasz']:.0f}. The low silhouette shows that operating contexts form overlapping, continuous regimes; the clusters are useful segments for profiling, not natural islands.")
fig("cluster_k_selection", "Figure — Choosing k"); fig("cluster_visual_profiles", "Figure — K-Means++ clusters (PCA view) and standardised cluster profiles"); fig("cluster_demand_boxplot", "Figure — Demand by cluster (post-hoc validation, not used for clustering)", w=10)
pr = rd("cluster_profiles.csv"); nm = rj("cluster_names.json"); pr["profile"] = pr.cluster.astype(str).map(nm)
table(pr[["cluster", "profile", "size", "share_%", "mean_count", "temp", "humidity", "windspeed", "workingday_share", "bad_weather_share", "top_hours", "top_months"]].round(2), "Table 10 — Cluster profiles")
P("<b>Hierarchical clustering</b> (agglomerative) needs the O(n²) distance matrix, so a random representative subset of 3,000 hours was used. The dendrogram and linkage comparison follow: single and average linkage produce tiny outlier clusters (minimum sizes 1 and 6) — their good Davies–Bouldin/silhouette values are misleading — while Ward gives balanced clusters.")
fig("cluster_dendrogram", "Figure — Ward dendrogram (last 30 merges, cut for k = 3)"); table(rd("hier_linkage.csv"), "Table 11 — Linkage comparison (3,000-hour sample, k = 3)")
P("<b>Extension: DBSCAN</b> (density-based; no k; sparse points become noise) was evaluated on the same sample; eps was chosen from the k-distance plot.")
fig("cluster_dbscan_kdist", "Figure — DBSCAN k-distance plot", w=9); table(rd("cluster_dbscan.csv"), "Table 12 — DBSCAN settings")

P("3.4 Controlled experiments E01–E09", H2)
def piv(code): d = rd(f"{code}.csv"); p = d.pivot_table(index="variant", columns=["task", "model"], values="mean"); p.columns = [f"{a[:3]}-{b}" for a, b in p.columns]; return p.reset_index()
P("<b>E01 — Missing values</b> (hidden zeros). Compared: untreated (zeros kept), median, mean, KNN, iterative (BayesianRidge) and native NaN handling (trees). Differences are very small (linear RMSE 81.61–81.71; tree 57.7–59.4) and within the fold standard deviation, so no strategy is clearly superior; "
  "native NaN support was best for the tree (57.7) and KNN for the linear model. Median imputation was kept in the saved pipelines for its simplicity and stability.")
table(piv("E01_missing_values"), "Table 13 — E01 (reg: RMSE, cla: F1; 5-fold CV)"); fig("E01_missing", "Figure — E01")
P("<b>E02 — Outliers.</b> Retaining valid extremes was compared with removing invalid rows, feature outliers (IQR, |Z|&gt;3) and target outliers (IQR) from the <i>training</i> folds only (validation folds untouched). "
  "Removing target outliers hurts clearly (linear 81.6 → 83.9; tree 59.2 → 63.1) because it deletes the rush-hour peaks the operator cares about; feature-outlier removal does not help either (tree classifier F1 0.851 → 0.842). "
  "Dropping the 22 invalid humidity rows is neutral to slightly positive. Decision: retain valid extremes, treat only invalid readings as missing.")
table(piv("E02_outliers"), "Table 14 — E02"); fig("E02_outliers", "Figure — E02")
P("<b>E03 — Scaling.</b> Scaling is irrelevant for the decision tree and nearly irrelevant for Ridge/Logistic (differences &lt; 0.01), but decisive for distance-based KNN (RMSE 136 → 65 with min-max, 69 with standardisation; F1 0.475 → 0.82). Standardisation is the default for linear models, no scaling for trees.")
table(piv("E03_scaling"), "Table 15 — E03"); fig("E03_scaling", "Figure — E03"); table(rd("E03_kmeans_scaling.csv"), "Table 16 — E03: K-Means silhouette with different scaling", fmt=3)
P("<b>E04 — Features.</b> Using only the 8 raw columns is very poor (RandomForest RMSE 145.7, F1 0.47) because the hour of the day is hidden in the timestamp. Adding basic datetime parts helps a lot; the full engineered set is best (RandomForest RMSE 44.3, F1 0.889; linear 81.6). "
  "Selecting 30 features with mutual information removed useful one-hot hour columns and made results worse, so the full set was kept.")
table(piv("E04_features"), "Table 17 — E04"); fig("E04_features", "Figure — E04")
P("<b>E05 — PCA.</b> PCA reduced 67 columns to 47 / 32 / 21 components (99 / 95 / 90 % variance) but lowered accuracy for every model, most for trees (the one-hot and binary structure is not compressible without loss); it is not used in the final models.")
table(piv("E05_pca"), "Table 18 — E05"); fig("E05_pca", "Figure — E05")
P("<b>E06 — Tuning</b> (Tables 5 and 8). Tuning mattered most for AdaBoost (regression RMSE 96.3 → 47.7; F1 0.767 → 0.873) and the single tree (63.5 → 56.0), moderately for XGBoost (44.8 → 41.1) and little for random forest and the linear model (the tuned Ridge picked the smallest alpha, i.e. effectively OLS).")
tt = rd("E07_regression_cv.csv")[["setting", "RMSE", "RMSE (±std)", "R2"]]; table(tt, "Table 19 — E07 regression CV: single tree vs AdaBoost")
table(rd("E07_classification_cv.csv")[["setting", "F1", "F1 (±std)", "ROC_AUC", "Recall"]], "Table 20 — E07 classification CV")
P("<b>E07 — Single tree vs AdaBoost.</b> AdaBoost is better on both tasks on the same folds and on the test set (regression RMSE 84.9 vs 90.9, R² 0.847 vs 0.825; classification F1 0.897 vs 0.836, ROC-AUC 0.975 vs 0.880), at the cost of longer fitting and a larger model (1.7 MB vs 81 KB for the regressors).")
e8 = pd.read_csv(R / "E08_init_summary.csv", header=[0, 1], index_col=0)
P("<b>E08 — Initialisation.</b> 30 single-start runs per initialisation (k = 3, identical data): k-means++ needed fewer iterations on average (26.2 vs 32.0) and had marginally lower mean inertia (58,201 vs 58,215) with similar silhouette (0.142 for both) and similar run time; "
  "the difference in final quality is small because k is small and the data well behaved, but k-means++ avoids some of the worst random starts (maximum inertia 60,731 vs 61,132).")
fig("E08_init", "Figure — E08 random vs k-means++ (30 runs)")
P("<b>E09 — K-Means++ vs hierarchical</b> (same 3,000-hour sample, same features, k = 3).")
table(rd("E09_kmeans_vs_hier.csv").rename(columns={"Unnamed: 0": "method"}), "Table 21 — E09")
P("K-Means++ has the best Calinski–Harabasz score and balanced clusters (minimum size 724); Ward agrees partly with it (ARI 0.46). Complete/average/single linkage give almost no agreement (ARI ≈ 0) and very small clusters, so they are unsuitable here.")

P("3.5 Fair comparison with the extension models", H2)
P("Random forest and XGBoost were evaluated with the same folds, preprocessing and a comparable randomised-search budget as the studied models. XGBoost has the best CV and test performance for both tasks "
  "(regression test RMSE 73.8, R² 0.884 vs 115.9 / 0.715 for linear regression; classification test ROC-AUC 0.978). It was automatically selected by the CV criterion. Note that on the test set AdaBoost reaches a higher classification F1 (0.897 vs 0.875) because of the distribution shift; "
  "the selection rule intentionally ignores the test set.")

# ================================================================================ 4 application
P("4. Application, screenshots and limitations", H1)
P("<b>Technology:</b> Streamlit (<font name='DV-I'>app/streamlit_app.py</font>) on top of an inference service (<font name='DV-I'>src/bikeml/predict.py</font>) that is shared with an optional FastAPI service. Models are loaded from <font name='DV-I'>models/*.joblib</font>; nothing is retrained at start-up.")
P("<b>Workflow:</b> new data → input validation → saved preprocessing pipeline → trained model → prediction/analysis → user-facing results. Pages: Overview · Data exploration · Single prediction (regression value, class label, probability gauge, cluster) · "
  "Batch prediction by CSV with export · Clusters (profiles, assignment of new records with K-Means) · Model comparison & experiments · Monitoring. The sidebar lets the user choose the regression and classification model and the decision threshold.")
P("<b>Validation and error handling:</b> missing required columns → clear error; reordered columns are accepted; extra leakage columns are ignored; unparseable datetime → row rejected and reported; non-numeric or impossible values and unknown categories → treated as missing and reported; "
  "season and working day are derived from the date when missing; values outside the training range or dates outside 2011–2012 raise an 'extreme / extrapolation' warning; windspeed = 0 is treated as missing. Sample files for every scenario are in <font name='DV-I'>data/sample_inputs/</font>.")
shots = ["Overview", "Data exploration", "Single prediction", "Batch prediction + validation report", "Clusters", "Model comparison & experiments", "Monitoring"]
P("<b>Application screenshots</b> (to be inserted by the team after launching the application with <font name='DV-I'>streamlit run app/streamlit_app.py</font>):")
for i, s in enumerate(shots, 1):
    b = Table([[Paragraph(f"Screenshot {i}: {s}", CAP)]], colWidths=[16 * cm], rowHeights=[3.2 * cm]); b.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), .6, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F6F6"))])); story += [b, Spacer(1, 5)]
P("<b>Testing.</b> 36 automated tests (pytest): split/leakage checks, cleaner behaviour, column-order independence, validation of all sample files, API success and error responses, and a headless run of every application page.")
P("<b>Limitations.</b> (1) One city and two years; (2) observed weather instead of forecasts; (3) test period differs from training in season mix and in demand level (growth), which lowers recall of tree models and triggers drift alerts; "
  "(4) the class threshold is an absolute count (259 rentals/h) and should be re-estimated as demand grows; (5) cluster structure is weak (silhouette ≈ 0.15); (6) hierarchical clustering cannot assign new records; "
  "(7) the random-forest model files are large (≈ 65 MB for regression); (8) the unit of validation grouping is the day, neighbouring days remain correlated; (9) the Dockerfile has not been built or tested.")

# ================================================================================ 5 bonus
P("5. Optional bonus evidence", H1)
P("Six challenges were implemented (three are required for bonus credit): Explainable AI, Automatic model selection, Robustness testing, Dynamic decision threshold, Model monitoring / drift, and REST API. Each adds functionality beyond the mandatory requirements; evidence is in notebook 06 and <font name='DV-I'>tests/test_api.py</font>.")
P("<b>B1 Explainable AI (SHAP).</b> TreeExplainer on the XGBoost models: global importance (mean |SHAP|) is led by hour (hour_cos, hour_sin), rush_hour, year_2012 and temperature; individual waterfall plots explain a rush-hour and a night-time record. Limitation: SHAP explains the model, not causality.")
for n, c in [("shap_reg_bar", "Figure — Global SHAP importance (regression)"), ("shap_reg_waterfall_rush", "Figure — Individual explanation: working-day 17:00 record"), ("shap_cls_bar", "Figure — Global SHAP importance (classification)")]: fig(n, c, w=11)
P("<b>B2 Automatic model selection.</b> The best tuned candidate per task (lowest CV RMSE / highest CV F1 on identical folds) is written to <font name='DV-I'>models/registry.json</font> and loaded by the application and API (selected: XGBoost for both tasks). Limitation: depends on the chosen metric; the test set is never consulted.")
P("<b>B3 Robustness testing.</b> Test inputs were perturbed with missing values (5–40 %), Gaussian noise (0.1–1.0 std) and extreme inputs (2–20 % of records), 5 repetitions per level. XGBoost degrades least (regression RMSE 73.8 clean → 75.7 with 40 % missing weather values, 90.8 with noise at 1 std, 94.6 with 20 % extreme records), "
  "the linear model degrades most (115.9 → 124–138).")
fig("B3_robustness", "Figure — Robustness: performance vs severity")
P("<b>B4 Dynamic decision threshold.</b> On the labelled test set the selected classifier shows how the threshold trades recall (0.90 at 0.2 → 0.70 at 0.8) against precision (0.91 → 0.98); the application exposes a threshold slider and the API accepts a threshold parameter.")
table(rd("B4_dynamic_threshold.csv"), "Table 22 — Threshold vs metrics (test set, selected classifier)"); fig("B4_threshold_confusions", "Figure — Confusion matrices at different thresholds")
P("<b>B5 Model monitoring / drift.</b> Alert criteria: PSI &gt; 0.25 or KS p &lt; 0.01 per input feature; monthly RMSE &gt; 1.25 × reference CV RMSE (51.4); positive-rate change &gt; 10 points. All five test months raise RMSE and positive-rate alerts, and temp/atemp (PSI 0.34/0.28) are flagged. "
  "Because the test months (Aug–Dec) differ in season from the development period, part of this shift is seasonal rather than a true change in behaviour — a limitation of a two-year dataset.")
table(rd("B5_feature_drift.csv").rename(columns={"Unnamed: 0": "feature"}), "Table 23 — Feature drift"); table(rd("B5_monitoring_windows.csv"), "Table 24 — Monthly monitoring windows"); fig("B5_drift", "Figure — Drift monitoring")
P("<b>B6 REST API.</b> FastAPI service (<font name='DV-I'>src/bikeml/api.py</font>): GET /health, GET /models, POST /predict, POST /predict/batch with interactive documentation at /docs; 10 tests show successful requests and error handling (422 for invalid input or unknown model, 415 for non-CSV uploads).")

# ================================================================================ 6 code ref
P("6. Source-code reference", H1)
table(pd.DataFrame([["src/bikeml/config.py, data.py", "paths, seeds, chronological split, target definition"], ["src/bikeml/features.py", "DataCleaner, FeatureEngineer, preprocessing / pipeline builders"], ["src/bikeml/evaluation.py", "metrics, identical CV splits, timing, model size"],
                    ["src/bikeml/predict.py, api.py", "validation + inference service, REST API"], ["notebooks/01 … 06", "analysis, models, experiments E01–E09, bonus"], ["scripts/make_notebooks.py", "builds and executes notebooks from notebooks_src/"],
                    ["app/streamlit_app.py", "user interface"], ["tests/", "pytest suite"], ["models/, results/, reports/figures/", "saved pipelines, metrics tables, figures"]], columns=["Path", "Purpose"]), widths=[6 * cm, 10.5 * cm])
P("Environment and reproduction instructions: README.md; library versions: results/environment.json; random seed 42.")

def foot(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey); c.drawString(2 * cm, 1.2 * cm, "Benha National University · Advanced Machine Learning · Bike Sharing Demand"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}"); c.restoreState()
doc = SimpleDocTemplate(str(ROOT / "reports" / "Technical_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm, title="Bike Sharing Demand - Technical Report", author="Team")
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=foot)
print("report built")
