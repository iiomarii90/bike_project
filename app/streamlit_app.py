"""Bike Sharing Demand - Streamlit application (overview, data exploration, single & batch prediction,
cluster view, model comparison, monitoring). Launch:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bikeml.config import DATA_PROCESSED, FIG_DIR, RESULTS_DIR, SAMPLE_DIR, SEASON_LABELS, WEATHER_LABELS
from bikeml.predict import BikeDemandService, InputError, validate

st.set_page_config(page_title="Bike Sharing Demand ML", page_icon="🚲", layout="wide")


@st.cache_resource(show_spinner="Loading saved models …")
def get_service():
    return BikeDemandService()


@st.cache_data
def load_dev():
    d = pd.read_csv(DATA_PROCESSED / "dev.csv", parse_dates=["datetime"])
    d["hour"], d["month"], d["year"] = d.datetime.dt.hour, d.datetime.dt.month, d.datetime.dt.year
    d["weather_label"], d["season_label"] = d.weather.map(WEATHER_LABELS), d.season.map(SEASON_LABELS)
    d["day_type"] = np.where(d.workingday == 1, "Working day", "Weekend/holiday")
    return d


def read_json(name):
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


def read_csv(name):
    p = RESULTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


try:
    svc = get_service()
except Exception as e:  # noqa: BLE001
    st.error(f"Saved models could not be loaded: {e}. Run the notebooks / `python scripts/make_notebooks.py` first.")
    st.stop()

st.sidebar.title("🚲 Bike Demand ML")
page = st.sidebar.radio("Navigate", ["Overview", "Data exploration", "Single prediction", "Batch prediction (CSV)", "Clusters", "Model comparison & experiments", "Monitoring (drift)"])
st.sidebar.markdown("---")
st.sidebar.subheader("Model selection")
reg_name = st.sidebar.selectbox("Regression model", svc.available("regression"), index=svc.available("regression").index(svc.default_model("regression")), help="Default = automatically selected best model by CV RMSE.")
cls_name = st.sidebar.selectbox("Classification model", svc.available("classification"), index=svc.available("classification").index(svc.default_model("classification")), help="Default = automatically selected best model by CV F1.")
thr = st.sidebar.slider("High-demand decision threshold", 0.05, 0.95, 0.50, 0.01, help="Probability above which an hour is labelled HIGH demand.")
st.sidebar.caption(f"HIGH demand = at least {svc.count_threshold:.0f} rentals per hour (75th percentile of the development data).")

# ----------------------------------------------------------------------------------------------- Overview
if page == "Overview":
    st.title("🚲 Bike Sharing Demand — End-to-End ML System")
    st.markdown("""
**Problem.** Operators must place the right number of bikes at the right time. This system uses the **calendar and the weather forecast** to
(1) **predict the number of rentals per hour** (regression), (2) flag **high-demand hours** (classification) and (3) assign the hour to an
**operating-context cluster** (K-Means++).

**Intended users:** fleet / rebalancing managers and city transport planners.  **Workflow:** new data → input validation → saved preprocessing pipeline → trained model → prediction → results.
""")
    a = read_json("audit.json")
    c = st.columns(4)
    c[0].metric("Raw records", f"{a.get('rows_raw', 0):,}")
    c[1].metric("Raw columns", a.get("cols_raw", 0))
    c[2].metric("Development / test rows", f"{a.get('dev_rows', 0):,} / {a.get('test_rows', 0):,}")
    c[3].metric("High-demand threshold", f"≥ {svc.count_threshold:.0f} rentals/h")
    t = svc.comparison_tables()
    st.subheader("Selected models (automatic selection on 5-fold CV, identical folds)")
    sel_r, sel_c = svc.default_model("regression"), svc.default_model("classification")
    rt = t["reg_test"].set_index("model") if "reg_test" in t else None
    ct = t["cls_test"]
    c1, c2 = st.columns(2)
    if rt is not None:
        c1.metric(f"Regression · {sel_r}  (test R²)", f"{rt.loc[sel_r, 'R2']:.3f}", f"RMSE {rt.loc[sel_r, 'RMSE']:.1f} rentals/h", delta_color="off")
    row = ct[(ct.model == sel_c) & (ct.threshold == "thr=0.50")].iloc[0]
    c2.metric(f"Classification · {sel_c} (test F1)", f"{row.F1:.3f}", f"ROC-AUC {row.ROC_AUC:.3f}", delta_color="off")
    st.info("Data: Kaggle *Bike Sharing Demand* (Capital Bikeshare 2011-2012, hourly, 10,886 rows). `casual`/`registered` are excluded to prevent target leakage. "
            "Limitations: one city, 2 years, observed (not forecast) weather; models should be re-trained as demand grows.")

# ------------------------------------------------------------------------------------- Data exploration
elif page == "Data exploration":
    st.title("📊 Dataset exploration (development data)")
    d = load_dev()
    f1, f2, f3 = st.columns(3)
    seasons = f1.multiselect("Season", list(SEASON_LABELS.values()), default=list(SEASON_LABELS.values()))
    years = f2.multiselect("Year", [2011, 2012], default=[2011, 2012])
    wk = f3.multiselect("Day type", ["Working day", "Weekend/holiday"], default=["Working day", "Weekend/holiday"])
    v = d[d.season_label.isin(seasons) & d.year.isin(years) & d.day_type.isin(wk)]
    st.caption(f"{len(v):,} of {len(d):,} rows selected")
    if len(v) == 0:
        st.warning("No rows match the filters.")
    else:
        st.dataframe(v[["datetime", "season", "holiday", "workingday", "weather", "temp", "atemp", "humidity", "windspeed", "count"]].describe().T.round(2))
        c1, c2 = st.columns(2)
        h = v.groupby(["hour", "day_type"])["count"].mean().reset_index()
        c1.plotly_chart(px.line(h, x="hour", y="count", color="day_type", markers=True, title="Average rentals by hour"), use_container_width=True)
        m = v.groupby(["year", "month"])["count"].sum().reset_index()
        c2.plotly_chart(px.line(m, x="month", y="count", color=m.year.astype(str), markers=True, title="Monthly total rentals"), use_container_width=True)
        c3, c4 = st.columns(2)
        c3.plotly_chart(px.box(v, x="weather_label", y="count", title="Rentals by weather"), use_container_width=True)
        c4.plotly_chart(px.scatter(v.sample(min(3000, len(v)), random_state=1), x="temp", y="count", color="season_label", opacity=.5, title="Temperature vs rentals"), use_container_width=True)
        c5, c6 = st.columns(2)
        c5.plotly_chart(px.histogram(v, x="count", nbins=50, title="Distribution of hourly rentals"), use_container_width=True)
        corr = v[["temp", "atemp", "humidity", "windspeed", "count"]].corr().round(2)
        c6.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation"), use_container_width=True)
    ins = read_json("eda_insights.json")
    if ins:
        with st.expander("Key insights from the EDA notebook"):
            st.write(f"- Working-day peaks at hours {ins.get('peak_hours_workday')} (≈{ins.get('peak_workday_mean', 0):.0f} rentals/h)\n- Registered users: {ins.get('registered_share_pct', 0):.0f}% of rentals\n"
                     f"- Bad weather (light rain/snow) reduces demand by ≈{ins.get('rain_drop_pct', 0):.0f}% vs clear sky\n- Best season: {ins.get('best_season')}")

# ----------------------------------------------------------------------------------- Single prediction
elif page == "Single prediction":
    st.title("🔮 Predict one hour")
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        date = c1.date_input("Date", pd.Timestamp("2012-06-15"))
        hour = c1.slider("Hour", 0, 23, 17)
        holiday = c2.selectbox("Public holiday?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        wd_auto = c2.checkbox("Derive working day from the date", True)
        workingday = c2.selectbox("Working day (if not derived)", [1, 0], format_func=lambda x: "Yes" if x else "No", disabled=wd_auto)
        weather = c3.selectbox("Weather", [1, 2, 3, 4], format_func=lambda x: f"{x} · {WEATHER_LABELS[x]}")
        temp = c1.number_input("Temperature (°C)", -30.0, 55.0, 28.0, 0.5)
        atemp = c2.number_input("Feels-like temperature (°C)", -30.0, 55.0, 31.0, 0.5)
        hum = c3.number_input("Humidity (%)", 0.0, 100.0, 45.0, 1.0)
        wind = c1.number_input("Wind speed", 0.0, 120.0, 11.0, 0.5)
        go_ = st.form_submit_button("Predict", type="primary")
    if go_:
        ts = pd.Timestamp(date) + pd.Timedelta(hours=int(hour))
        rec = pd.DataFrame([{"datetime": ts, "season": np.nan, "holiday": holiday, "workingday": np.nan if wd_auto else workingday, "weather": weather, "temp": temp, "atemp": atemp, "humidity": hum, "windspeed": wind}])
        try:
            res, val = svc.predict(rec, reg_name, cls_name, thr)
        except InputError as e:
            st.error(str(e)); st.stop()
        r = res.iloc[0]
        if r.status == "rejected":
            st.error("Input rejected: " + r.notes)
        else:
            a, b, c = st.columns(3)
            a.metric("Predicted rentals this hour", f"{r.predicted_count:.0f}", help=f"Model: {reg_name}")
            b.metric("Demand class", r.high_demand_label, f"P(high) = {r.high_demand_probability:.1%}", delta_color="off")
            c.metric("Operating-context cluster", f"{svc.cluster_names.get(int(r.cluster), r.cluster)}")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=float(r.high_demand_probability) * 100, number={"suffix": " %"}, title={"text": f"Probability of HIGH demand (threshold {thr:.0%})"},
                                         gauge={"axis": {"range": [0, 100]}, "threshold": {"line": {"color": "red", "width": 4}, "value": thr * 100}, "bar": {"color": "#4C78A8"}}))
            fig.update_layout(height=260, margin=dict(t=60, b=10)); st.plotly_chart(fig, use_container_width=True)
            if r.status == "warning":
                st.warning("Notes: " + r.notes)

# ------------------------------------------------------------------------------------ Batch prediction
elif page == "Batch prediction (CSV)":
    st.title("📁 Batch prediction from CSV")
    st.markdown("Required columns (any order): `datetime, season, holiday, workingday, weather, temp, atemp, humidity, windspeed`. Extra columns (`casual, registered, count`) are ignored.")
    with st.expander("Download sample inputs"):
        for p in sorted(SAMPLE_DIR.glob("*.csv")):
            st.download_button(p.name, p.read_bytes(), file_name=p.name, key=p.name)
    up = st.file_uploader("Upload a CSV file", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file as CSV: {e}"); st.stop()
        try:
            res, val = svc.predict(df, reg_name, cls_name, thr)
        except InputError as e:
            st.error(f"❌ {e}"); st.stop()
        n_ok, n_w, n_r = (res.status == "ok").sum(), (res.status == "warning").sum(), (res.status == "rejected").sum()
        a, b, c, d_ = st.columns(4)
        a.metric("Rows", len(res)); b.metric("OK", int(n_ok)); c.metric("With warnings", int(n_w)); d_.metric("Rejected", int(n_r))
        if n_r:
            st.error(f"{n_r} row(s) were rejected (see the 'notes' column).")
        if n_w:
            st.warning("Some values were missing, unknown or extreme; they were handled automatically by the saved pipeline.")
        st.dataframe(res, use_container_width=True)
        ok = res[res.predicted_count.notna()]
        if len(ok):
            t = ok.assign(datetime=pd.to_datetime(ok.datetime, errors="coerce", format="mixed")).sort_values("datetime")
            st.plotly_chart(px.line(t, x="datetime", y="predicted_count", markers=True, title="Predicted rentals", color_discrete_sequence=["#4C78A8"]), use_container_width=True)
        with st.expander("Validation report"):
            st.dataframe(val.issues, use_container_width=True)
        st.download_button("⬇️ Export predictions (CSV)", res.to_csv(index=False).encode(), "bike_predictions.csv", "text/csv", type="primary")

# --------------------------------------------------------------------------------------------- Clusters
elif page == "Clusters":
    st.title("🧩 Operating-context clusters (K-Means++)")
    prof = read_csv("cluster_profiles.csv"); fin = read_json("cluster_final.json")
    st.caption(f"k = {fin.get('k')} · silhouette {fin.get('Silhouette', float('nan')):.3f} · Davies-Bouldin {fin.get('Davies_Bouldin', float('nan')):.2f} · Calinski-Harabasz {fin.get('Calinski_Harabasz', float('nan')):.0f}. Clusters use time + weather only (no demand labels).")
    if prof is not None:
        prof["profile"] = prof.cluster.map(svc.cluster_names)
        st.dataframe(prof.set_index("profile").round(2), use_container_width=True)
        st.plotly_chart(px.bar(prof, x="profile", y="mean_count", color="profile", title="Mean rentals per hour by cluster (post-hoc)"), use_container_width=True)
    for f, cap in [("cluster_visual_profiles.png", "Clusters in PCA space and standardised profiles"), ("cluster_dendrogram.png", "Hierarchical (Ward) dendrogram on a 3,000-hour sample — offline analysis; new records are assigned with K-Means only"), ("cluster_k_selection.png", "Elbow / silhouette / Davies-Bouldin / Calinski-Harabasz")]:
        if (FIG_DIR / f).exists():
            st.image(str(FIG_DIR / f), caption=cap)
    st.subheader("Assign a new hour to a cluster")
    c1, c2, c3, c4 = st.columns(4)
    dte = c1.date_input("Date", pd.Timestamp("2012-07-10"), key="cd"); h = c1.slider("Hour", 0, 23, 8, key="ch")
    t_ = c2.number_input("Temperature (°C)", -30.0, 55.0, 25.0, key="ct"); hu = c3.number_input("Humidity (%)", 1.0, 100.0, 60.0, key="chu")
    w_ = c4.number_input("Wind speed", 0.0, 120.0, 10.0, key="cw"); we = c4.selectbox("Weather", [1, 2, 3, 4], key="cwe")
    rec = pd.DataFrame([{"datetime": pd.Timestamp(dte) + pd.Timedelta(hours=int(h)), "season": np.nan, "holiday": 0, "workingday": np.nan, "weather": we, "temp": t_, "atemp": t_, "humidity": hu, "windspeed": w_}])
    cl = int(svc.cluster_model().predict(validate(rec).data)[0])
    st.success(f"Cluster **{cl}** — {svc.cluster_names.get(cl)}")

# --------------------------------------------------------------------------- Model comparison & experiments
elif page == "Model comparison & experiments":
    st.title("📈 Model comparison and experiments")
    t = svc.comparison_tables()
    tab1, tab2, tab3, tab4 = st.tabs(["Regression", "Classification", "Experiments E01–E09", "Bonus evidence"])
    with tab1:
        st.subheader("Independent test set (chronological hold-out, models selected on CV only)")
        st.dataframe(t["reg_test"].round(3), use_container_width=True)
        st.plotly_chart(px.bar(t["reg_test"], x="model", y="RMSE", color="model", title="Test RMSE (lower is better)"), use_container_width=True)
        st.subheader("5-fold CV: default vs tuned (E06)"); st.dataframe(t["reg_cv"].round(3), use_container_width=True)
        for f in ["reg_test_pred_vs_actual.png", "reg_test_residuals.png"]:
            if (FIG_DIR / f).exists(): st.image(str(FIG_DIR / f))
    with tab2:
        st.dataframe(t["cls_test"].round(3), use_container_width=True)
        st.plotly_chart(px.bar(t["cls_test"][t["cls_test"].threshold == "thr=0.50"], x="model", y=["F1", "ROC_AUC", "Recall", "Precision"], barmode="group", title="Test metrics at threshold 0.5"), use_container_width=True)
        st.subheader("5-fold CV: default vs tuned (E06)"); st.dataframe(t["cls_cv"].round(3), use_container_width=True)
        for f in ["cls_test_roc_confusion.png", "cls_logreg_diagnostics.png"]:
            if (FIG_DIR / f).exists(): st.image(str(FIG_DIR / f))
    with tab3:
        for code, title in [("E01_missing_values", "E01 · Missing values"), ("E02_outliers", "E02 · Outliers"), ("E03_scaling", "E03 · Scaling"), ("E04_features", "E04 · Features"), ("E05_pca", "E05 · PCA")]:
            d = read_csv(f"{code}.csv")
            if d is not None:
                st.markdown(f"**{title}** (5-fold CV; RMSE for regression, F1 for classification)")
                st.dataframe(d.pivot_table(index="variant", columns=["task", "model"], values="mean").round(3), use_container_width=True)
        for code, title in [("E07_regression_cv", "E07 · Decision tree vs AdaBoost (regression, CV)"), ("E07_classification_cv", "E07 · Decision tree vs AdaBoost (classification, CV)"), ("E08_init_summary", "E08 · random vs k-means++"), ("E09_kmeans_vs_hier", "E09 · K-Means++ vs hierarchical")]:
            d = read_csv(f"{code}.csv")
            if d is not None:
                st.markdown(f"**{title}**"); st.dataframe(d.round(3), use_container_width=True)
    with tab4:
        st.markdown("Bonus challenges: SHAP explanations, automatic model selection, robustness testing, dynamic threshold, drift monitoring, REST API.")
        for f in ["shap_reg_bar.png", "shap_reg_waterfall_rush.png", "B3_robustness.png"]:
            if (FIG_DIR / f).exists(): st.image(str(FIG_DIR / f))

# ---------------------------------------------------------------------------------------------- Monitoring
else:
    st.title("🛰️ Monitoring — data & performance drift")
    st.caption("Reference = development period; monitored = test period (Aug–Dec 2012). Alert: PSI > 0.25 or KS p < 0.01; monthly RMSE > 1.25 × reference CV RMSE; positive-rate change > 10 pts. "
               "Part of the shift is seasonal (test months differ from the Jan–Jul-heavy training months) and part is real growth.")
    d = read_csv("B5_feature_drift.csv"); m = read_csv("B5_monitoring_windows.csv")
    if d is not None: st.dataframe(d.round(4), use_container_width=True)
    if m is not None:
        st.dataframe(m.round(3), use_container_width=True)
        st.plotly_chart(px.line(m, x="window", y="RMSE", markers=True, title="Monthly RMSE"), use_container_width=True)
    if (FIG_DIR / "B5_drift.png").exists(): st.image(str(FIG_DIR / "B5_drift.png"))
    st.json(read_json("B5_alerts.json"))
