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

# ================================================================== Incidents & Correlation
LEVEL_COLORS = {"INFO": "#9c9c9c", "WARNING": "#fbb315", "ERROR": "#dc3c3d", "CRITICAL": "#dc3c3d"}


def incident_label(i: dict) -> str:
    star = " ✔ known failure" if i["contains_labelled_failure"] else ""
    return (f"{i['incident_id']} · {i['run']} · {i['start'][:19].replace('T', ' ')} · {i['priority']} · "
            f"root: {i['root_cause_service']} · {', '.join(i['triggers'])}{star}")


def evidence_graph(inc: dict) -> go.Figure:
    """Services (bottom) <- anomalies (middle) <- VMs (top); dependency arrows api -> scheduler -> compute."""
    order = config.CONTEXT["service_order"]
    pos = {s: (i * 2.0, 0.0) for i, s in enumerate(order)}
    an = anomalies[anomalies["anomaly_id"].isin(inc["anomaly_ids"])].reset_index(drop=True)
    for k, r in an.iterrows():
        pos[r["anomaly_id"]] = (k * 4.0 / max(len(an) - 1, 1) if len(an) > 1 else 2.0, 1.0)
    vms = inc["instance_ids"]
    for k, v in enumerate(vms):
        pos[v] = (k * 4.0 / max(len(vms) - 1, 1) if len(vms) > 1 else 2.0, 2.0)
    fig = go.Figure()

    def edge(a, b, color, dash=None):
        fig.add_scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines", hoverinfo="skip",
                        line=dict(color=color, width=2, dash=dash), showlegend=False)
    for s, callees in config.CONTEXT["dependencies"].items():
        for c in callees:
            edge(s, c, "#cccccc", "dot")
    for _, r in an.iterrows():
        edge(r["anomaly_id"], r["service"], "#999999")
        if r["instance_id"] in pos:
            edge(r["instance_id"], r["anomaly_id"], "#999999")
    svc_color = [config.STATUS_COLORS["High"] if s == inc["root_cause_service"] else SC[s] for s in order]
    fig.add_scatter(x=[pos[s][0] for s in order], y=[0] * 3, mode="markers+text", text=order, textposition="bottom center",
                    marker=dict(size=34, color=svc_color, line=dict(color="white", width=2)), name="service",
                    hovertext=[f"{s}{' (root-cause candidate)' if s == inc['root_cause_service'] else ''}" for s in order],
                    hoverinfo="text")
    if len(an):
        fig.add_scatter(x=[pos[a][0] for a in an["anomaly_id"]], y=[1] * len(an), mode="markers+text",
                        text=an["anomaly_id"], textposition="middle right", name="anomaly",
                        marker=dict(size=18, symbol="diamond", color="#f18a59", line=dict(color="white", width=2)),
                        hovertext=[f"{r.anomaly_id}: {r.metric} = {r.value:.2f} (baseline {r.baseline:.2f})"
                                   for r in an.itertuples()], hoverinfo="text")
    if vms:
        fig.add_scatter(x=[pos[v][0] for v in vms], y=[2] * len(vms), mode="markers+text", name="VM",
                        text=[v[:8] for v in vms], textposition="top center",
                        marker=dict(size=16, color=config.NORMAL_COLOR, line=dict(color="white", width=2)),
                        hovertext=vms, hoverinfo="text")
    fig.update_layout(template="plotly_white", height=340, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis=dict(visible=False, range=[-0.8, 5.2]), yaxis=dict(visible=False, range=[-0.6, 2.6]),
                      legend=dict(orientation="h", y=1.1), title="Evidence graph (root-cause candidate in red)")
    return fig


with tabs["Incidents & Correlation"]:
    st.header("Incidents & correlation")
    if not incidents:
        st.info("Run `python pipeline.py` to build incidents.")
    else:
        inc_sel = [i for i in incidents if i["run"] in runs]
        st.caption("Anomalies within ±60 s are grouped; events are linked by request_id and instance_id. "
                   "Root-cause candidate = service with the earliest service-level anomaly.")
        tbl = pd.DataFrame([{"incident": i["incident_id"], "run": i["run"], "start": i["start"][:19].replace("T", " "),
                             "priority": i["priority"], "services": ", ".join(i["services"]),
                             "anomalies": i["n_anomalies"], "VMs": len(i["instance_ids"]),
                             "triggers": ", ".join(i["triggers"]), "root cause": i["root_cause_service"],
                             "known failure": "✔" if i["contains_labelled_failure"] else ""} for i in inc_sel])
        st.dataframe(tbl, hide_index=True, width="stretch", height=250)
        if inc_sel:
            default = sorted(range(len(inc_sel)), key=lambda k: (not inc_sel[k]["contains_labelled_failure"],
                                                                 -len(inc_sel[k]["services"]),
                                                                 inc_sel[k]["priority"] != "High"))[0]
            inc = st.selectbox("Incident", inc_sel, index=default, format_func=incident_label)
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"#### Root-cause candidate: `{inc['root_cause_service']}`")
                st.write(inc["root_cause_reason"])
                st.markdown(f"**Services:** {', '.join(inc['services'])} · **Triggers:** {', '.join(inc['triggers'])}  \n"
                            f"**VMs:** {', '.join(v[:8] for v in inc['instance_ids']) or '-'}  \n"
                            f"**Impacted callers:** {', '.join(inc['impacted_upstream']) or '-'}  \n"
                            f"**Context:** {inc['context']['environment']} · {inc['context']['version']}")
            with c2:
                st.plotly_chart(evidence_graph(inc), width="stretch")
            tl = pd.DataFrame(inc["timeline"])
            if len(tl):
                tl["time"] = pd.to_datetime(tl["time"])
                fig = px.scatter(tl, x="time", y="service", color="level", color_discrete_map=LEVEL_COLORS,
                                 hover_data={"message": True, "template_id": True, "instance_id": True},
                                 category_orders={"service": config.CONTEXT["service_order"]},
                                 title="Event timeline")
                fig.update_traces(marker=dict(size=11, line=dict(color="white", width=1)))
                fig.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(tl[["time", "service", "level", "template_id", "message"]], hide_index=True,
                             width="stretch", height=300)

# ================================================================== Predictions & Risk
with tabs["Predictions & Risk"]:
    st.header("Predictions & risk")
    if predictions is None or model_metrics is None:
        st.info("Run `python pipeline.py` to train the prediction model.")
    else:
        mm = model_metrics
        st.caption(f"Early-warning model: RandomForest trained on features from only the first "
                   f"{int(100 * mm['setup']['prefix_ratio'])} % of each VM's events. Probabilities are out-of-fold "
                   f"(each VM is scored by a model that never saw it).")
        rc = p_sel["risk_level"].value_counts()
        k = st.columns(5)
        k[0].metric("🔴 High risk", int(rc.get("High", 0)))
        k[1].metric("🟠 Medium risk", int(rc.get("Medium", 0)))
        k[2].metric("🟢 Low risk", int(rc.get("Low", 0)))
        k[3].metric("RF F1 (CV)", f"{mm['cross_validation']['random_forest']['f1']:.2f}",
                    help=f"{mm['cross_validation']['k_folds']}-fold stratified CV")
        k[4].metric("Baseline LR F1 (CV)", f"{mm['cross_validation']['logistic_regression']['f1']:.2f}")

        st.subheader("Risk table")
        lv = st.multiselect("Risk level", ["High", "Medium", "Low"], default=["High", "Medium"])
        rt = p_sel[p_sel["risk_level"].isin(lv)].assign(
            risk=lambda d: d["risk_level"].map(RISK_ICON), known_failure=lambda d: d["label"].map({1: "✔", 0: ""}),
            stall_watchdog=lambda d: d.apply(lambda r: f"fired {r['alert_lead_s']:.0f}s before spawn done"
                                             if r["stall_alert"] == 1 else "", axis=1))
        st.dataframe(style_risk(rt[["instance_id", "run", "failure_probability", "risk", "top_features", "stall_s",
                                    "stall_watchdog", "known_failure"]]),
                     hide_index=True, width="stretch", height=260)

        st.subheader("Model quality")
        rows = []
        for name, key in [("RandomForest", "random_forest"), ("Logistic regression (baseline)", "logistic_regression")]:
            h, c = mm["holdout_test"][key], mm["cross_validation"][key]
            rows.append({"model": name, "hold-out P": h["precision"], "hold-out R": h["recall"], "hold-out F1": h["f1"],
                         "CV P": c["precision"], "CV R": c["recall"], "CV F1": c["f1"], "CV ROC-AUC": c["roc_auc"],
                         "mean fold F1": c["mean_fold_f1"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Hold-out test set: {mm['holdout_test']['n_test']} VMs containing only "
                   f"{mm['holdout_test']['n_failures_in_test']} failure - with 4 labelled failures in total, perfect "
                   f"scores are expected from one strong timing signal and should not be over-interpreted.")
        c1, c2 = st.columns(2)
        c1.image(str(config.FIGURES / "06_confusion_matrix.png"), width="stretch")
        c2.image(str(config.FIGURES / "07_feature_importance.png"), width="stretch")

        lk, wd = mm["leakage_check"], mm["stall_watchdog"]
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Leakage check**")
            st.metric("Run-identification AUC (our features)", lk["run_identification_auc_with_our_features"],
                      help="Can our features tell which log file a VM came from? 0.5 = no")
            st.metric("…with time features added", lk["run_identification_auc_with_leaky_time_features"])
            st.caption("Time-of-day / timestamps identify the run perfectly, so they are excluded.")
        with c2:
            st.markdown("**How early can we predict?** (CV F1 vs share of events seen)")
            sens = pd.DataFrame(mm["prefix_sensitivity_cv"]).T.reset_index(names="prefix")
            sens["events seen"] = sens["events_seen_of_28"].astype(int).astype(str) + " / 28"
            fig = px.bar(sens, x="events seen", y="f1", text="f1", color_discrete_sequence=[config.NORMAL_COLOR])
            fig.update_layout(template="plotly_white", height=230, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1.1])
            st.plotly_chart(fig, width="stretch")
        with c3:
            st.markdown("**Real-time stall watchdog**")
            st.write(wd["rule"])
            st.metric("Failures caught (abnormal run)", f"{wd['abnormal_run']['TP']} / "
                      f"{wd['abnormal_run']['TP'] + wd['abnormal_run']['FN']}",
                      help=f"false positives: {wd['abnormal_run']['FP']}; alerts in normal runs: {wd['alerts_in_normal_runs']}")
            leads = sorted(wd["lead_time_s_before_spawn_completes"].values())
            st.metric("Warning lead time", f"{leads[0]:.0f}-{leads[-1]:.0f} s", help="before the slow spawn finished")

        if forecasts:
            st.subheader("Trend forecast: time to threshold")
            fc = pd.DataFrame(forecasts["latest"])
            fc = fc[fc["run"].isin(runs)]
            st.dataframe(fc[["run", "service", "metric", "current", "threshold", "slope_per_min",
                             "minutes_to_threshold", "status"]], hide_index=True, width="stretch")
            c1, c2, c3 = st.columns(3)
            fr = c1.selectbox("Run", runs, index=runs.index("normal2") if "normal2" in runs else 0, key="fc_run")
            fs = c2.selectbox("Service", sorted(metrics["service"].unique()), key="fc_svc")
            fm = c3.selectbox("Metric", list(config.TREND_THRESHOLDS), index=1, key="fc_met")
            g = metrics[(metrics["run"] == fr) & (metrics["service"] == fs)].sort_values("window_start").tail(90)
            n = forecasts["last_n_windows"]
            last = g.tail(n)
            fig = go.Figure()
            fig.add_scatter(x=g["window_start"], y=g[fm], mode="lines", name=fm, line=dict(color=SC[fs], width=2))
            y = last[fm].astype(float)
            if y.notna().sum() >= 3:
                import numpy as np
                t = np.arange(len(y))
                b, a = np.polyfit(t[y.notna()], y[y.notna()], 1)
                fut = 30
                xs = pd.date_range(last["window_start"].iloc[0], periods=len(y) + fut, freq="1min")
                fig.add_scatter(x=xs, y=a + b * np.arange(len(xs)), mode="lines", name=f"trend (last {n} min) + 30 min",
                                line=dict(color="#666666", dash="dash", width=1.5))
            fig.add_hline(y=config.TREND_THRESHOLDS[fm], line_color=config.STATUS_COLORS["High"], line_dash="dot",
                          annotation_text="threshold")
            fig.update_layout(**PLOT_LAYOUT, height=320, legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch")
            pre = pd.DataFrame(forecasts["pre_incident_backtest"])
            if len(pre):
                with st.expander("Back-test: was there a rising trend in the 15 minutes before each incident?"):
                    st.dataframe(pre, hide_index=True, width="stretch")
                    st.caption("Honest result: before every incident the metrics were flat (minutes-to-threshold in "
                               "the hundreds or none) - these failures were sudden, so a linear trend gives no early "
                               "warning here; the VM-level model and the stall watchdog do.")

# ================================================================== Ask the Advisor
with tabs["Ask the Advisor"]:
    st.header("Ask the Advisor")

    @st.cache_resource
    def get_advisor():
        from agents.advisor_agent import AdvisorAgent
        return AdvisorAgent()

    try:
        advisor = get_advisor()
    except FileNotFoundError:
        advisor = None
        st.info("Run `python pipeline.py` first.")
    if advisor is not None:
        st.caption(f"LLM: **Gemini `{advisor.model}`**" if advisor.api_key else
                   "LLM: **off** (no GEMINI_API_KEY in .env) → answers come from the rule-based fallback, "
                   "built from the same evidence.")
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Explain an incident or VM")
            inc_sel = [i for i in (incidents or []) if i["run"] in runs]
            opts = [i["incident_id"] for i in sorted(inc_sel, key=lambda i: (not i["contains_labelled_failure"],
                                                                              -len(i["services"]),
                                                                              i["priority"] != "High"))]
            opts += [p for p in p_sel.loc[p_sel["risk_level"] != "Low", "instance_id"]]
            target = st.selectbox("Incident / VM", opts,
                                  format_func=lambda t: t if t.startswith("INC-") else f"VM {t[:8]} (risk table)")
            if st.button("Explain this", type="primary") and target:
                ex = advisor.explain(target)
                st.success(ex["summary"])
                cf = ex.get("confidence", {})
                st.markdown(f"**Confidence:** {cf.get('level')} ({cf.get('source')}: {cf.get('value')})  \n"
                            f"**Expected impact:** {ex.get('expected_impact')}")
                for n, a_ in enumerate(ex.get("recommended_actions", []), 1):
                    st.markdown(f"**{n}. {a_['title']}** - {a_['action']}  \n*Why:* {a_['why']}  \n"
                                f"*Expected recovery:* {a_['expected_recovery']}")
                ev = ex.get("evidence", {})
                if ev.get("metrics"):
                    st.markdown("**Metric evidence**  \n" + "  \n".join(f"- {m_}" for m_ in ev["metrics"]))
                if ev.get("prediction"):
                    st.markdown("**Prediction**  \n" + "  \n".join(f"- {p_}" for p_ in ev["prediction"]))
                if ev.get("log_lines"):
                    st.code("\n".join(ev["log_lines"]), language="log")
        with c2:
            st.subheader("Chat")
            if "chat" not in st.session_state:
                st.session_state.chat = []
            examples = ["Why is latency high on nova-api?", "What should I do?", "Which service is most at risk?",
                        "Which VMs are likely to fail and why?"]
            ex_cols = st.columns(2)
            clicked = None
            for i, q in enumerate(examples):
                if ex_cols[i % 2].button(q, key=f"ex{i}"):
                    clicked = q
            q = st.chat_input("Ask about anomalies, incidents, risk…") or clicked
            if q:
                with st.spinner("Thinking…"):
                    r = advisor.ask(q, run=None if run_choice == "All runs" else run_choice)
                st.session_state.chat.append((q, r["answer"], r["source"]))
            for q_, a_, s_ in reversed(st.session_state.chat[-6:]):
                with st.chat_message("user"):
                    st.write(q_)
                with st.chat_message("assistant"):
                    st.markdown(a_)
                    st.caption(f"source: {s_}")

# ================================================================== Agent workflow
with tabs["Agent workflow"]:
    st.header("Agent workflow")
    st.graphviz_chart("""
    digraph G {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#257de0", fontname="Helvetica"];
      raw [label="Raw logs\\n3 files, 207,820 lines\\n+ anomaly_labels.txt", fillcolor="#f2f2f2", color="#999999"];
      a1 [label="1  ParserAgent\\nregex parse, templates,\\nlabels"];
      a2 [label="2  AnomalyAgent\\nrolling z-score (1-min)\\n+ IsolationForest (per VM)"];
      a3 [label="3  CorrelationAgent\\n±60 s grouping, request/\\ninstance links, root cause"];
      a4 [label="4  PredictionAgent\\nRandomForest early warning,\\nstall watchdog, trends"];
      a5 [label="5  AdvisorAgent\\nplaybook + Gemini Q&A\\n(rule-based fallback)"];
      ui [label="Streamlit dashboard", fillcolor="#f2f2f2", color="#999999"];
      raw -> a1 [label="  .log"]; a1 -> a2 [label="parsed.parquet"]; a2 -> a3 [label="anomalies.parquet"];
      a3 -> a4 [label="incidents.json"]; a2 -> a4 [label="metrics.parquet"];
      a4 -> a5 [label="predictions.parquet\\nforecasts.json"]; a3 -> a5; a5 -> ui [label="advisor_report.json"];
    }""")
    st.dataframe(pd.DataFrame([
        ["1 ParserAgent", "raw .log files, labels", "Regex designed from the real line format; masks ids/numbers → 104 templates",
         "parsed.parquet, templates.csv, parser_stats.json"],
        ["2 AnomalyAgent", "parsed.parquet", "1-min metrics per service, rolling z-score (30 windows, |z|>3), normal-spike rule; "
         "IsolationForest on per-VM template counts + timing (trained on normal runs)", "metrics.parquet, anomalies.parquet/json"],
        ["3 CorrelationAgent", "anomalies, parsed", "Groups anomalies within ±60 s, links events by request_id / instance_id, "
         "earliest service-level anomaly = root cause, adds environment context", "incidents.json"],
        ["4 PredictionAgent", "parsed, metrics, incidents", "RandomForest on the first 50 % of each VM's events (+ LR baseline, "
         "leakage check), stall watchdog, linear-trend time-to-threshold", "predictions.parquet, forecasts.json, model_metrics.json"],
        ["5 AdvisorAgent", "all outputs + playbook.py", "explain(): root cause, evidence, actions, confidence, impact; "
         "ask(): Gemini answers only from a JSON evidence pack, rule-based fallback", "advisor_report.json, chat answers"],
    ], columns=["agent", "input", "logic", "output"]), hide_index=True, width="stretch")
    st.caption("Agents communicate through files in data/processed/, so the dashboard loads results instantly "
               "without re-running the models. One command runs everything: `python pipeline.py`.")
