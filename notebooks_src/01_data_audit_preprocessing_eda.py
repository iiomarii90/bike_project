# %% [markdown]
# # Notebook 01 — Problem definition, data audit, preprocessing & EDA
# **Benha National University · Advanced Machine Learning · End-to-End ML project**
#
# ## 1. Problem definition
# **Real-world problem.** Bike-sharing operators must have the right number of bikes in the right place at the right hour.
# Too few bikes → lost trips and unhappy users; too many → idle capital and rebalancing cost.
#
# **Intended users.** Operations / fleet-rebalancing managers and city transport planners (non-programmers → they use the Streamlit app).
#
# **Practical value.** Forecast tomorrow's hourly demand from the calendar and the weather forecast, flag hours with *high demand*,
# and understand the typical *demand profiles* (when/where conditions look alike) to schedule rebalancing trucks and maintenance.
#
# | Task | Target | Definition |
# |---|---|---|
# | Regression | `count` | total rentals in the hour |
# | Classification | `high_demand` | 1 if `count` ≥ 75th percentile of the **development** set (threshold learned without test data) |
# | Clustering | none (unsupervised) | operating-context profiles from time + weather only — labels/targets are excluded |
#
# **Prediction time & available features.** Predictions are made ahead of the hour using the *calendar* (date/time, season, holiday,
# working day) and the *weather forecast* (weather type, temp, feels-like temp, humidity, wind speed).
# `casual` and `registered` are only known after the hour and `casual + registered = count` → **removed to prevent target leakage**.
#
# ## 2. Data source, licensing, limitations
# * **Source:** Kaggle competition *Bike Sharing Demand* (`train.csv`), built from the Capital Bikeshare (Washington D.C.) 2011–2012 hourly
#   rental log joined with weather data; original research dataset: Fanaee-T & Gama (2013), UCI ML Repository *Bike Sharing Dataset* (CC BY 4.0).
#   Public data, no confidential or personal records.
# * **Size:** 10,886 rows × 12 columns (≥ 10,000 × 10 ✔), numeric + categorical-coded variables.
# * **Limitations:** a single city, only days 1–19 of each month are labelled, 2 years of history, no station-level or event information,
#   weather is *observed* weather (in production a forecast would be noisier).
#
# | Column | Meaning |
# |---|---|
# | datetime | hourly timestamp |
# | season | 1 spring(Jan-Mar), 2 summer, 3 fall, 4 winter |
# | holiday / workingday | public holiday flag / neither weekend nor holiday |
# | weather | 1 clear, 2 mist, 3 light rain/snow, 4 heavy rain/snow |
# | temp, atemp | temperature and "feels-like" temperature (°C) |
# | humidity, windspeed | relative humidity (%), wind speed |
# | casual, registered, count | rentals by non-members / members / total (**count = target**) |

# %%
raw = load_raw()
print(raw.shape); display(raw.head()); display(raw.dtypes.to_frame("dtype").T)

# %% [markdown]
# ## 3. Data audit (missing values, duplicates, inconsistencies, invalid records)
# %%
audit = {}
audit["rows_raw"], audit["cols_raw"] = int(raw.shape[0]), int(raw.shape[1])
audit["explicit_missing_cells"] = int(raw.isna().sum().sum())
audit["duplicated_rows"] = int(raw.duplicated().sum())
audit["duplicated_timestamps"] = int(raw.datetime.duplicated().sum())
audit["windspeed_zero"] = int((raw.windspeed == 0).sum())
audit["windspeed_min_nonzero"] = float(raw.windspeed[raw.windspeed > 0].min())
audit["humidity_zero"] = int((raw.humidity == 0).sum())
audit["humidity_zero_dates"] = [str(d) for d in raw.loc[raw.humidity == 0, "datetime"].dt.date.unique()]
audit["weather_4_rows"] = int((raw.weather == 4).sum())
audit["leak_check_max_abs_diff"] = float((raw.casual + raw.registered - raw["count"]).abs().max())
# timeline regularity
full = pd.date_range(raw.datetime.min(), raw.datetime.max(), freq="h")
audit["hours_in_span"], audit["hours_present"] = len(full), int(raw.datetime.nunique())
audit["max_day_of_month"] = int(raw.datetime.dt.day.max())
# consistency checks
audit["season_vs_month_mismatch"] = int((raw.season != ((raw.datetime.dt.month - 1) // 3 + 1)).sum())
wd = ((raw.datetime.dt.dayofweek < 5) & (raw.holiday == 0)).astype(int)
audit["workingday_inconsistent"] = int((wd != raw.workingday).sum())
display(pd.Series(audit).to_frame("value"))

# %% [markdown]
# **Findings.**
# * No explicit NaN cells, no duplicated rows → but the file **does contain hidden quality problems**:
# * `windspeed == 0` in 1,313 rows while the smallest real reading is 6.0032 → a *missing-value code / sensor floor* (MNAR-like: calm
#   periods and station outages), not true zero wind.
# * `humidity == 0` in 22 rows, all on a single day (2011-03-10) → impossible physical value (sensor failure) → invalid records.
# * `weather == 4` occurs once → extremely rare category (valid, kept; handled by `handle_unknown='ignore'`).
# * `casual + registered == count` exactly → leakage columns, dropped.
# * Only days 1–19 of each month are labelled → missing hours *between* months, so time-series lags are not usable; features are calendar based.
#
# Because the explicit-missing audit is clean, the **genuine missing-value problem is the zero-coded windspeed/humidity** (≈12.5 % of rows).
# For the controlled missing-value *robustness* study (Notebook 06) we additionally inject synthetic missingness, clearly labelled as simulation.

# %%
miss_view = raw[["windspeed", "humidity"]].replace(0, np.nan).isna().mean().mul(100).round(2).to_frame("% hidden-missing")
display(miss_view)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
raw.windspeed.plot.hist(bins=40, ax=ax[0], color="#4C78A8"); ax[0].set_title("windspeed (raw): spike at 0"); ax[0].set_xlabel("windspeed")
raw.humidity.plot.hist(bins=40, ax=ax[1], color="#F58518"); ax[1].set_title("humidity (raw): 22 impossible zeros"); ax[1].set_xlabel("humidity (%)")
mm = raw.set_index("datetime")[["windspeed"]].eq(0).resample("ME").mean().mul(100)
mm.plot(ax=ax[2], legend=False, color="#E45756"); ax[2].set_title("% zero windspeed per month"); ax[2].set_ylabel("%")
savefig("audit_hidden_missing")

# %% [markdown]
# ### Possible causes of the missing values
# Zero-wind rows are spread across all months (not concentrated in one period) → consistent with a sensor/recording floor (values below
# the minimum resolution are written as 0) rather than a single outage; humidity zeros come from **one** faulty day.
# Handling: treat as missing (`DataCleaner`) and compare imputation strategies in experiment **E01**.

# %% [markdown]
# ### Dataset size / quality log (changes through preprocessing)
# %%
dev, test = chrono_split(raw)
X_dev, y_dev = split_xy(dev); X_test, y_test = split_xy(test)
thr = demand_threshold(y_dev)
size_log = pd.DataFrame([
    ["raw file", raw.shape[0], raw.shape[1], "12 columns incl. casual/registered/count"],
    ["drop duplicates", raw.drop_duplicates().shape[0], raw.shape[1], "0 duplicates found"],
    ["drop leakage columns (casual, registered)", raw.shape[0], raw.shape[1] - 2, "target-leakage prevention"],
    ["invalid humidity==0 → NaN (kept, imputed)", raw.shape[0], raw.shape[1] - 2, "22 cells; rows kept"],
    ["windspeed==0 → NaN (kept, imputed)", raw.shape[0], raw.shape[1] - 2, "1,313 cells; rows kept"],
    ["chronological split: development", len(dev), 9, f"{dev.datetime.min().date()} → {dev.datetime.max().date()}"],
    ["chronological split: independent test", len(test), 9, f"{test.datetime.min().date()} → {test.datetime.max().date()}"],
    ["feature engineering (engineered set)", len(dev), 9 + 14, "datetime expanded to calendar/cyclic features"],
], columns=["step", "rows", "columns", "note"])
display(size_log)
audit["high_demand_threshold"] = thr; audit["dev_rows"], audit["test_rows"] = len(dev), len(test)
audit["dev_positive_rate"] = float(to_class_target(y_dev, thr).mean()); audit["test_positive_rate"] = float(to_class_target(y_test, thr).mean())
size_log.to_csv(RESULTS_DIR / "size_log.csv", index=False)
print("High-demand threshold (count >= %.0f): dev positive rate %.3f | test positive rate %.3f" % (thr, audit["dev_positive_rate"], audit["test_positive_rate"]))
dev.to_csv(DATA_PROCESSED / "dev.csv", index=False); test.to_csv(DATA_PROCESSED / "test.csv", index=False)

# %% [markdown]
# ## 4. Outlier analysis (IQR and Z-score) — extreme ≠ invalid
# %%
def outlier_table(df, cols):
    rows = []
    for c in cols:
        s = df[c]; q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        z = (s - s.mean()) / s.std()
        rows.append([c, int(((s < lo) | (s > hi)).sum()), round(100 * ((s < lo) | (s > hi)).mean(), 2), int((z.abs() > 3).sum()), round(lo, 2), round(hi, 2)])
    return pd.DataFrame(rows, columns=["column", "IQR outliers", "IQR %", "|Z|>3", "lower fence", "upper fence"])
ot = outlier_table(dev, ["count", "temp", "atemp", "humidity", "windspeed"]); display(ot); ot.to_csv(RESULTS_DIR / "outliers.csv", index=False)
rush = dev[dev["count"] > ot.loc[0, "upper fence"]]
print("Share of IQR-outlier hours that are working-day rush hours (7-9, 16-19):",
      round(rush.datetime.dt.hour.isin([7, 8, 9, 16, 17, 18, 19]).mean() * 100, 1), "%")
print("→ the 'outliers' of count are genuine rush-hour peaks (valid, informative) and are NOT removed by default; E02 tests this decision.")

# %% [markdown]
# ## 5. Before / after preprocessing
# %%
cl = DataCleaner().fit_transform(X_dev)
imp_before = X_dev.windspeed
from sklearn.impute import SimpleImputer, KNNImputer
cols = ["temp", "atemp", "humidity", "windspeed"]
med = pd.Series(SimpleImputer(strategy="median").fit_transform(cl[cols])[:, 3])
knn = pd.Series(KNNImputer(n_neighbors=5).fit_transform(cl[cols])[:, 3])
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for a, (s, t) in zip(ax, [(imp_before, "before (raw)"), (med, "after median imputation"), (knn, "after KNN imputation")]):
    s.plot.hist(bins=40, ax=a, color="#54A24B"); a.set_title(f"windspeed — {t}"); a.set_xlabel("windspeed")
savefig("before_after_windspeed")
print(pd.DataFrame({"raw": imp_before.describe(), "median-imputed": med.describe(), "knn-imputed": knn.describe()}).round(2))

# scaling comparison for one skewed feature set
from sklearn.preprocessing import StandardScaler, MinMaxScaler
Zs = StandardScaler().fit_transform(cl[["temp", "humidity", "windspeed"]].fillna(cl.median(numeric_only=True)))
Zm = MinMaxScaler().fit_transform(cl[["temp", "humidity", "windspeed"]].fillna(cl.median(numeric_only=True)))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
cl[["temp", "humidity", "windspeed"]].boxplot(ax=ax[0]); ax[0].set_title("original units")
pd.DataFrame(Zs, columns=["temp", "humidity", "windspeed"]).boxplot(ax=ax[1]); ax[1].set_title("standardization (z-score)")
pd.DataFrame(Zm, columns=["temp", "humidity", "windspeed"]).boxplot(ax=ax[2]); ax[2].set_title("min-max scaling [0,1]")
savefig("before_after_scaling")

# %% [markdown]
# ## 6. Feature engineering, feature selection and PCA
# New features: calendar (`hour, month, dayofweek, year_2012, is_weekend`), cyclic encodings (`hour_sin/cos, month_sin/cos`),
# `rush_hour` (working day & hours 7-9/16-19), `temp_diff` (feels-like − real), `temp_hum` (temperature × humidity), `windspeed_missing` flag.
# %%
fe_pipe = Pipeline([("clean", DataCleaner()), ("fe", FeatureEngineer("engineered")), ("prep", build_preprocessor("engineered", "standard", "median"))])
Zdev = fe_pipe.fit_transform(X_dev)
names = fe_pipe.named_steps["prep"].get_feature_names_out()
print("matrix:", Zdev.shape)
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
mi = pd.Series(mutual_info_regression(Zdev, y_dev, random_state=SEED), index=names).sort_values(ascending=False)
rf = RandomForestRegressor(150, max_depth=12, n_jobs=1, random_state=SEED).fit(Zdev, y_dev)
imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
mi.head(15)[::-1].plot.barh(ax=ax[0], color="#4C78A8"); ax[0].set_title("Mutual information with count (top 15)")
imp.head(15)[::-1].plot.barh(ax=ax[1], color="#F58518"); ax[1].set_title("Random-forest importance (top 15)")
savefig("feature_selection")
save_json({"mutual_info_top10": mi.head(10).to_dict(), "rf_importance_top10": imp.head(10).to_dict()}, "feature_selection.json")

from sklearn.decomposition import PCA
pca = PCA(random_state=SEED).fit(Zdev); cum = np.cumsum(pca.explained_variance_ratio_)
n95 = int(np.searchsorted(cum, .95) + 1); n99 = int(np.searchsorted(cum, .99) + 1)
plt.figure(figsize=(6.5, 3.8)); plt.plot(range(1, len(cum) + 1), cum, marker=".")
plt.axhline(.95, ls="--", c="r"); plt.axvline(n95, ls=":", c="r"); plt.xlabel("# principal components"); plt.ylabel("cumulative explained variance")
plt.title(f"PCA: {n95} components keep 95 % of the variance (of {Zdev.shape[1]})"); savefig("pca_variance")
print("components for 95%:", n95, "| 99%:", n99); save_json({"n_features": Zdev.shape[1], "pca95": n95, "pca99": n99}, "pca.json")

# %% [markdown]
# ## 7. Exploratory data analysis — 12 analytical questions (Plotly interactive + static copies for the report)
# Only the **development** set is explored (test data stays untouched). `casual`/`registered` are used *only for description*, never as model inputs.
# %%
import plotly.express as px, plotly.graph_objects as go
eda = dev.copy()
eda["hour"] = eda.datetime.dt.hour; eda["month"] = eda.datetime.dt.month; eda["year"] = eda.datetime.dt.year
eda["dow"] = eda.datetime.dt.day_name(); eda["ym"] = eda.datetime.dt.to_period("M").dt.to_timestamp()
eda["weather_lbl"] = eda.weather.map(WEATHER_LABELS); eda["season_lbl"] = eda.season.map(SEASON_LABELS)
eda["daytype"] = np.where(eda.workingday == 1, "Working day", "Weekend/holiday")
insights = {}

# %% [markdown]
# **Q1. How does total demand evolve month by month, and is there year-over-year growth?** (line)
# %%
m = eda.groupby(["ym"])["count"].sum().reset_index(); m["year"] = m.ym.dt.year; m["month"] = m.ym.dt.month
display(px.line(m, x="month", y="count", color=m.year.astype(str), markers=True, title="Q1 · Monthly total rentals by year (labelled days only)", labels={"count": "rentals", "color": "year"}))
plt.figure(figsize=(7, 3.8))
for y, g in m.groupby("year"): plt.plot(g.month, g["count"], marker="o", label=str(y))
plt.xlabel("month"); plt.ylabel("total rentals"); plt.title("Q1 · Monthly rentals by year (line)"); plt.legend(); savefig("eda_q01_line", False)
g = eda.groupby("year")["count"].mean(); insights["yoy_growth_pct"] = float((g[2012] / g[2011] - 1) * 100)
print("Average hourly demand in 2012 (Jan-Aug) vs 2011 (full year): +%.1f %% (partly seasonal mix, but clearly growing)" % insights["yoy_growth_pct"])

# %% [markdown]
# **Q2. How is demand split between registered commuters and casual riders across months?** (area)
# %%
a = eda.groupby("ym")[["casual", "registered"]].sum().reset_index()
display(px.area(a, x="ym", y=["registered", "casual"], title="Q2 · Registered vs casual rentals per month (area)", labels={"value": "rentals", "ym": "month"}))
plt.figure(figsize=(8, 3.8)); plt.stackplot(a.ym, a.registered, a.casual, labels=["registered", "casual"], colors=["#4C78A8", "#F58518"])
plt.legend(loc="upper left"); plt.title("Q2 · Registered vs casual rentals per month (area)"); plt.ylabel("rentals"); savefig("eda_q02_area", False)
insights["registered_share_pct"] = float(eda.registered.sum() / eda["count"].sum() * 100)

# %% [markdown]
# **Q3. What does the distribution of hourly demand look like?** (histogram)
# %%
display(px.histogram(eda, x="count", nbins=60, marginal="box", title="Q3 · Distribution of hourly rentals (right-skewed)"))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); eda["count"].plot.hist(bins=60, ax=ax[0], color="#4C78A8"); ax[0].set_title("Q3 · count (skew=%.2f)" % eda["count"].skew()); ax[0].set_xlabel("rentals / hour")
np.log1p(eda["count"]).plot.hist(bins=60, ax=ax[1], color="#54A24B"); ax[1].set_title("log1p(count) (skew=%.2f)" % np.log1p(eda["count"]).skew()); ax[1].set_xlabel("log(1+rentals)"); savefig("eda_q03_hist", False)
insights["count_skew"] = float(eda["count"].skew()); insights["count_mean"] = float(eda["count"].mean()); insights["count_median"] = float(eda["count"].median())

# %% [markdown]
# **Q4. At which hours does demand peak, and how differently on working days vs weekends?** (line)
# %%
h = eda.groupby(["hour", "daytype"])["count"].mean().reset_index()
display(px.line(h, x="hour", y="count", color="daytype", markers=True, title="Q4 · Average rentals by hour of day"))
plt.figure(figsize=(8, 3.8))
for k, g in h.groupby("daytype"): plt.plot(g.hour, g["count"], marker="o", label=k)
plt.xticks(range(0, 24, 2)); plt.xlabel("hour of day"); plt.ylabel("mean rentals"); plt.legend(); plt.title("Q4 · Hourly profile: commuter peaks vs leisure hump"); savefig("eda_q04_hour_line", False)
wk = h[h.daytype == "Working day"].set_index("hour")["count"]; insights["peak_hours_workday"] = [int(i) for i in wk.nlargest(2).index]
insights["peak_workday_mean"] = float(wk.max())

# %% [markdown]
# **Q5. Which season has the highest average demand?** (bar)
# %%
s = eda.groupby("season_lbl")["count"].mean().reset_index().sort_values("count")
display(px.bar(s, x="season_lbl", y="count", color="season_lbl", title="Q5 · Mean hourly rentals by season", labels={"count": "mean rentals/hour", "season_lbl": "season"}))
plt.figure(figsize=(7, 3.8)); plt.bar(s.season_lbl, s["count"], color=["#9ecae1", "#6baed6", "#3182bd", "#08519c"]); plt.xticks(rotation=15); plt.ylabel("mean rentals/hour"); plt.title("Q5 · Demand by season (bar)"); savefig("eda_q05_bar_season", False)
insights["best_season"] = s.iloc[-1].season_lbl; insights["season_mean"] = s.set_index("season_lbl")["count"].round(1).to_dict()

# %% [markdown]
# **Q6. What share of total rentals is booked in each weather condition?** (pie)
# %%
w = eda.groupby("weather_lbl")["count"].sum().reset_index()
display(px.pie(w, names="weather_lbl", values="count", title="Q6 · Share of total rentals by weather"))
plt.figure(figsize=(5.5, 5)); plt.pie(w["count"], labels=w.weather_lbl, autopct="%1.1f%%", startangle=90, colors=["#4C78A8", "#F58518", "#E45756", "#79706E"]); plt.title("Q6 · Rentals by weather (pie)"); savefig("eda_q06_pie_weather", False)

# %% [markdown]
# **Q7. How much does weather depress demand per hour?** (box)
# %%
display(px.box(eda, x="weather_lbl", y="count", color="weather_lbl", title="Q7 · Hourly rentals by weather condition"))
plt.figure(figsize=(8, 4)); eda.boxplot(column="count", by="weather_lbl", ax=plt.gca(), grid=False); plt.suptitle(""); plt.title("Q7 · Rentals by weather (box)"); plt.xlabel(""); plt.xticks(rotation=10); plt.ylabel("rentals/hour"); savefig("eda_q07_box_weather", False)
wm = eda.groupby("weather")["count"].mean(); insights["weather_mean"] = wm.round(1).to_dict(); insights["rain_drop_pct"] = float((1 - wm.get(3, np.nan) / wm[1]) * 100)

# %% [markdown]
# **Q8. How does temperature relate to demand, and does the relation differ by season?** (scatter)
# %%
display(px.scatter(eda.sample(3000, random_state=1), x="temp", y="count", color="season_lbl", opacity=.6, trendline="lowess", title="Q8 · Temperature vs rentals"))
sm = eda.sample(3000, random_state=1); plt.figure(figsize=(7, 4)); sc = plt.scatter(sm.temp, sm["count"], c=sm.season, cmap="viridis", s=8, alpha=.6)
plt.colorbar(sc, label="season"); plt.xlabel("temperature (°C)"); plt.ylabel("rentals/hour"); plt.title("Q8 · Temperature vs demand (scatter)"); savefig("eda_q08_scatter_temp", False)
insights["corr_temp_count"] = float(eda.temp.corr(eda["count"]))

# %% [markdown]
# **Q9. Which combination of hour and temperature band yields the most demand?** (bubble)
# %%
eda["temp_band"] = pd.cut(eda.temp, [0, 10, 20, 30, 45], labels=["<10", "10-20", "20-30", ">30"])
b = eda.groupby(["hour", "temp_band"], observed=True).agg(mean_count=("count", "mean"), n=("count", "size")).reset_index()
display(px.scatter(b, x="hour", y="mean_count", size="n", color="temp_band", title="Q9 · Mean demand per hour × temperature band (bubble size = #observations)"))
plt.figure(figsize=(8, 4))
for k, g in b.groupby("temp_band", observed=True): plt.scatter(g.hour, g.mean_count, s=g.n * 1.2, alpha=.55, label=str(k))
plt.legend(title="temp °C"); plt.xlabel("hour"); plt.ylabel("mean rentals"); plt.title("Q9 · Bubble: hour × temperature band"); savefig("eda_q09_bubble", False)

# %% [markdown]
# **Q10. Which numerical variables are correlated (multicollinearity check)?**
# %%
cc = eda[["temp", "atemp", "humidity", "windspeed", "count", "casual", "registered"]].replace({"windspeed": {0: np.nan}}).corr()
display(px.imshow(cc.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Q10 · Correlation matrix"))
plt.figure(figsize=(6, 5)); plt.imshow(cc, cmap="RdBu_r", vmin=-1, vmax=1); plt.xticks(range(len(cc)), cc.columns, rotation=45); plt.yticks(range(len(cc)), cc.columns)
for i in range(len(cc)):
    for j in range(len(cc)): plt.text(j, i, f"{cc.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(); plt.title("Q10 · Correlation heatmap"); plt.grid(False); savefig("eda_q10_corr", False)
insights["corr_temp_atemp"] = float(cc.loc["temp", "atemp"]); insights["corr_humidity_count"] = float(cc.loc["humidity", "count"])

# %% [markdown]
# **Q11. Do holidays/working days change total demand and its hourly shape?**
# %%
hd = eda.groupby(["workingday", "holiday"])["count"].agg(["mean", "size"]).round(1).reset_index(); display(hd)
display(px.box(eda, x="daytype", y="count", color="daytype", title="Q11 · Demand on working vs non-working days"))
plt.figure(figsize=(5.5, 3.8)); eda.boxplot(column="count", by="daytype", grid=False, ax=plt.gca()); plt.suptitle(""); plt.title("Q11 · Working vs non-working days"); plt.xlabel(""); plt.ylabel("rentals/hour"); savefig("eda_q11_box_daytype", False)

# %% [markdown]
# **Q12. Which user segment drives the commute peak? (registered vs casual by hour)**
# %%
hh = eda.groupby("hour")[["casual", "registered"]].mean()
display(px.line(hh.reset_index(), x="hour", y=["casual", "registered"], markers=True, title="Q12 · Casual vs registered by hour"))
hh.plot(figsize=(7, 3.6), marker="o"); plt.ylabel("mean rentals"); plt.title("Q12 · Casual vs registered by hour"); savefig("eda_q12_segments", False)
insights["casual_peak_hour"] = int(hh.casual.idxmax()); insights["registered_peak_hour"] = int(hh.registered.idxmax())

# %% [markdown]
# ## 8. Actionable insights (summary)
# %%
save_json(insights, "eda_insights.json"); save_json(audit, "audit.json"); display(pd.Series(insights).to_frame("value"))
print("""
1. Demand has two commuter peaks (≈08:00 and 17:00-18:00) on working days but a single midday hump on weekends → schedule rebalancing trucks BEFORE 07:00 and 16:00 on working days.
2. Average demand grew strongly from 2011 to 2012 → a `year` effect must be modelled (and models re-trained regularly).
3. Summer/Fall are the high seasons, Spring the low one → fleet size and maintenance windows should follow the season.
4. Rain/snow (weather 3-4) cuts hourly demand dramatically vs clear weather → use weather forecasts to release bikes for repair on bad-weather hours.
5. Registered members (~81 % of rentals) create the sharp commute peaks at 08:00 and 17:00-18:00; casual riders show a broad afternoon plateau (12:00-17:00) → target casual riders with promotions in off-peak hours.
6. temp and atemp are almost collinear (r≈0.99) → regularisation / feature selection or PCA is advisable for linear models.
7. windspeed==0 and humidity==0 are sensor artefacts (not real values) → treat as missing, never as real observations.
""")
