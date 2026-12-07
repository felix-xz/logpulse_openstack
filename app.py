"""LogPulse Streamlit dashboard. Loads the precomputed outputs in data/processed/ (run `python pipeline.py` first).

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config

st.set_page_config(page_title="LogPulse - Predictive Incident Intelligence", page_icon="📈", layout="wide")
SC = config.SERVICE_COLORS
RISK_ICON = {"High": "🔴 High", "Medium": "🟠 Medium", "Low": "🟢 Low"}
PLOT_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified")


# ------------------------------------------------------------------ data loading (cached)
@st.cache_data
def load_parquet(path: str) -> pd.DataFrame | None:
    """Read a parquet output if it exists."""
    return pd.read_parquet(path) if Path(path).exists() else None


@st.cache_data
def load_json(path: str):
    """Read a JSON output if it exists."""
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


stats = load_json(str(config.PARSER_STATS_PATH))
metrics = load_parquet(str(config.METRICS_PATH))
anomalies = load_parquet(str(config.ANOMALIES_PARQUET))
inst_scores = load_parquet(str(config.INSTANCE_SCORES_PATH))
anom_eval = load_json(str(config.ANOMALY_METRICS_PATH))
incidents = load_json(str(config.INCIDENTS_PATH))
predictions = load_parquet(str(config.PREDICTIONS_PATH))
forecasts = load_json(str(config.FORECASTS_PATH))
model_metrics = load_json(str(config.MODEL_METRICS_PATH))

if stats is None or metrics is None or anomalies is None:
    st.error("No outputs found. Run `python pipeline.py` first, then refresh this page.")
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("📈 LogPulse")
st.sidebar.caption("Predictive incident intelligence for OpenStack logs")
RUNS = ["abnormal", "normal1", "normal2"]
run_choice = st.sidebar.selectbox("Log run", ["All runs"] + RUNS, index=1,
                                  help="abnormal = run with injected failures; normal1/2 = normal operation")
runs = RUNS if run_choice == "All runs" else [run_choice]
st.sidebar.markdown("---")
st.sidebar.markdown("**Pipeline**  \n1️⃣ Parser → 2️⃣ Anomaly → 3️⃣ Correlation → 4️⃣ Prediction → 5️⃣ Advisor")
st.sidebar.caption("Dataset: Loghub OpenStack (Zenodo 8196385)")


def service_risk(m: pd.DataFrame, a: pd.DataFrame, pred: pd.DataFrame | None) -> pd.DataFrame:
    """Service health table: volume, errors, latency, anomalies and a simple risk level."""
    g = m.groupby("service")
    t = pd.DataFrame({
        "log lines": g["log_volume"].sum(),
        "errors": g["error_count"].sum(),
        "warnings": g["warning_count"].sum(),
        "p95 latency (s)": g["p95_resp_time"].median().round(3),
    })
    t["error rate %"] = (100 * t["errors"] / t["log lines"]).round(3)
    real = a[a["classification"] == "real_anomaly"]
    t["real anomalies"] = real.groupby("service").size().reindex(t.index, fill_value=0)
    t["normal spikes"] = a[a["classification"] == "normal_spike"].groupby("service").size().reindex(
        t.index, fill_value=0)
    t["high-risk VMs"] = 0
    if pred is not None:
        hi = pred[pred["risk_level"] == "High"]
        t.loc["nova-compute", "high-risk VMs"] = len(hi)  # VMs run on the compute host
    t["risk"] = "Low"
    t.loc[(t["real anomalies"] >= 1) | (t["high-risk VMs"] >= 1), "risk"] = "Medium"
    t.loc[(t["real anomalies"] >= 3) | (t["high-risk VMs"] >= 2), "risk"] = "High"
    t["risk"] = t["risk"].map(RISK_ICON)
    return t.reset_index()


def style_risk(df: pd.DataFrame, col: str = "risk"):
    """Colour a risk column with the status palette (icon + text keep it readable without colour)."""
    def _c(v):
        for k, c in config.STATUS_COLORS.items():
            if isinstance(v, str) and k in v:
                return f"background-color: {c}33"
        return ""
    return df.style.map(_c, subset=[col])


m_sel = metrics[metrics["run"].isin(runs)]
a_sel = anomalies[anomalies["run"].isin(runs)]
p_sel = predictions[predictions["run"].isin(runs)] if predictions is not None else None

tab_names = ["Overview", "EDA", "Anomalies", "Incidents & Correlation", "Predictions & Risk",
             "Ask the Advisor", "Agent workflow"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))

# ================================================================== Overview
with tabs["Overview"]:
    st.header("Overview")
    st.caption(f"Run: **{run_choice}** · environment `{config.CONTEXT['environment']}`")
    total = int(m_sel["log_volume"].sum())
    errors = int(m_sel["error_count"].sum())
    k = st.columns(5)
    k[0].metric("Total log lines", f"{total:,}")
    k[1].metric("Services", m_sel["service"].nunique())
    k[2].metric("Error rate", f"{100 * errors / max(total, 1):.3f} %", help=f"{errors} ERROR/CRITICAL lines")
    k[3].metric("Real anomalies", int((a_sel["classification"] == "real_anomaly").sum()),
                help=f"plus {int((a_sel['classification'] == 'normal_spike').sum())} normal spikes")
    k[4].metric("High-risk instances",
                "-" if p_sel is None else int((p_sel["risk_level"] == "High").sum()))

    st.subheader("Service health")
    health = service_risk(m_sel, a_sel, p_sel)
    st.dataframe(style_risk(health), hide_index=True, width="stretch")

    st.subheader("Log volume per minute")
    fig = px.line(m_sel, x="window_start", y="log_volume", color="service", facet_row="run" if len(runs) > 1 else None,
                  color_discrete_map=SC, labels={"window_start": "", "log_volume": "lines / min"}, height=320 * len(runs))
    fig.update_traces(line_width=1.5)
    fig.update_yaxes(matches=None)
    fig.update_layout(**PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lines parsed", f"{stats['parsed_lines']:,}", help=f"{stats['unparsed_lines']} unparsed")
    c2.metric("Log templates", stats["n_templates"])
    c3.metric("VM instances", f"{stats['n_instances']:,}", help=f"{stats['n_labelled_instances']} labelled as failed")

# ================================================================== EDA
with tabs["EDA"]:
    st.header("Exploratory data analysis")
    st.caption("Key charts from notebooks/01_eda.ipynb")
    captions = {
        "01_volume_over_time.png": "Event volume per service. Note normal2 at 06:25: API traffic stops after a keystone 503 - a real outage.",
        "02_response_time.png": "API response time: p50 0.26 s, p95 0.38 s; the 4.16 s spike precedes the 06:25 outage.",
        "03_errors_warnings.png": "ERROR lines come in 24-line tracebacks from the image-cache manager (InvalidDiskInfo).",
        "04_instance_boxplots.png": "The 4 labelled failed VMs have normal sequence length but much longer spawn time (29-51 s vs ~20 s).",
        "05_resource_usage.png": "Resource tracker: used RAM only toggles between 0 and 1 VM - no rising resource trend exists in this dataset.",
    }
    for fname, cap in captions.items():
        p = config.FIGURES / fname
        if p.exists():
            st.image(str(p), caption=cap, width="stretch")
    st.info("**Key finding:** the injected failures produce **no ERROR lines and no new templates**. They show up as "
            "**timing**: the step *Creating image → VM started* takes 22-44 s instead of ~13 s.")

# ================================================================== Anomalies
with tabs["Anomalies"]:
    st.header("Anomalies")
    st.caption("Statistical detector (rolling z-score on 1-minute metrics) + ML detector (IsolationForest per VM)")
    f1, f2, f3 = st.columns(3)
    svc_f = f1.multiselect("Service", sorted(anomalies["service"].unique()), default=sorted(anomalies["service"].unique()))
    cls_f = f2.multiselect("Classification", ["real_anomaly", "normal_spike"], default=["real_anomaly", "normal_spike"])
    kind_f = f3.multiselect("Detector", ["window", "instance"], default=["window", "instance"],
                            help="window = statistical detector, instance = IsolationForest")
    a_f = a_sel[a_sel["service"].isin(svc_f) & a_sel["classification"].isin(cls_f) & a_sel["kind"].isin(kind_f)]
    show = a_f.drop(columns=["evidence"]).assign(
        known_failure=a_f["label"].map({1: "✔ labelled", 0: ""}),
        value=a_f["value"].round(3), baseline=a_f["baseline"].round(3)).drop(columns=["label"])
    st.dataframe(show, hide_index=True, width="stretch", height=300)

    st.subheader("Metric trend with anomaly markers")
    c1, c2, c3 = st.columns(3)
    run_c = c1.selectbox("Run ", runs, key="an_run")
    svc_c = c2.selectbox("Service ", sorted(metrics["service"].unique()), index=1, key="an_svc")
    met_c = c3.selectbox("Metric", config.METRICS_TO_SCORE, index=config.METRICS_TO_SCORE.index("max_spawn_time"))
    mm = metrics[(metrics["run"] == run_c) & (metrics["service"] == svc_c)]
    fig = go.Figure()
    fig.add_scatter(x=mm["window_start"], y=mm[met_c], mode="lines", name=met_c, line=dict(color=SC[svc_c], width=2),
                    connectgaps=True)
    fig.add_scatter(x=mm["window_start"], y=mm[f"{met_c}_baseline"], mode="lines", name="rolling baseline",
                    line=dict(color="#999999", width=1.5, dash="dot"))
    aa = anomalies[(anomalies["run"] == run_c) & (anomalies["service"] == svc_c) & (anomalies["kind"] == "window")]
    for cls, color, sym in [("real_anomaly", config.STATUS_COLORS["High"], "x"),
                            ("normal_spike", config.STATUS_COLORS["Low"], "circle")]:
        pts = mm[mm["window_start"].isin(aa.loc[aa["classification"] == cls, "window_start"])]
        if len(pts):
            fig.add_scatter(x=pts["window_start"], y=pts[met_c], mode="markers", name=cls.replace("_", " "),
                            marker=dict(color=color, size=12, symbol=sym, line=dict(color="white", width=2)))
    fig.update_layout(**PLOT_LAYOUT, height=350, yaxis_title=met_c, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    if inst_scores is not None and anom_eval is not None:
        st.subheader("ML detector: IsolationForest score per VM")
        ev = anom_eval["abnormal_run_heldout"]
        k = st.columns(4)
        k[0].metric("Precision (abnormal run)", f"{ev['precision']:.2f}")
        k[1].metric("Recall", f"{ev['recall']:.2f}")
        k[2].metric("F1", f"{ev['f1']:.2f}")
        k[3].metric("Labelled failures' rank", ", ".join(map(str, anom_eval["rank_of_labelled_instances_in_abnormal_run"])),
                    help="rank by anomaly score among the abnormal-run VMs (1 = most abnormal)")
        s = inst_scores[inst_scores["run"].isin(runs)].assign(
            status=lambda d: d["label"].map({1: "labelled failure", 0: "normal / unlabelled"}))
        fig = px.scatter(s, x="start", y="if_score", color="status", hover_data=["instance_id", "duration_s", "max_gap_s"],
                         color_discrete_map={"labelled failure": config.FAILED_COLOR,
                                             "normal / unlabelled": config.NORMAL_COLOR},
                         labels={"start": "VM start time", "if_score": "anomaly score (higher = stranger)"})
        fig.add_hline(y=anom_eval["threshold_score"], line_dash="dot", line_color="#666666",
                      annotation_text="threshold (99th pct of normal runs)")
        fig.update_traces(marker=dict(size=8, line=dict(color="white", width=1)))
        fig.update_layout(**PLOT_LAYOUT, height=350)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Evidence")
    for _, r in a_f.sort_values("score", ascending=False).head(25).iterrows():
        tag = "🔴" if r["classification"] == "real_anomaly" else "🟢"
        known = " · ✔ known failure" if r["label"] else ""
        title = (f"{tag} {r['anomaly_id']} · {r['run']} · {r['service']} · {r['window_start']:%Y-%m-%d %H:%M:%S} · "
                 f"{r['metric']} = {r['value']:.2f} (baseline {r['baseline']:.2f}){known}")
        with st.expander(title):
            st.markdown(f"**Detector:** {r['kind']} · **classification:** {r['classification']} · "
                        f"**score:** {r['score']}  \n**Triggered:** {r['triggered_metrics']}")
            if r["instance_id"]:
                st.markdown(f"**Instance:** `{r['instance_id']}`")
            st.code("\n".join(r["evidence"]), language="log")

# ================================================================== Day 2 tabs
for name in ["Incidents & Correlation", "Predictions & Risk", "Ask the Advisor", "Agent workflow"]:
    with tabs[name]:
        st.info("Available after Day 2 (run `python pipeline.py`).")
