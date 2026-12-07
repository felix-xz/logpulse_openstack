"""Agent 2 - AnomalyAgent: finds abnormal behaviour with two complementary detectors.

1. Statistical detector on 1-minute service metrics (rolling z-score) -> "what went wrong when".
2. ML detector (IsolationForest) on per-instance event-count vectors   -> "which VM looks abnormal".
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

import config

log = logging.getLogger("AnomalyAgent")

# minimum standard deviation per metric, so a flat baseline (std = 0) does not give infinite z
STD_FLOOR = {"log_volume": 5.0, "error_count": 1.0, "warning_count": 1.0,
             "error_rate": 0.02, "p95_resp_time": 0.1, "non_2xx_count": 1.0, "max_spawn_time": 1.0}
SPAWN_RE = r"Took ([\d.]+) seconds to spawn"
# features that describe WHEN / WHERE a run happened; never used by the models (leakage guard)
NUMERIC_FEATURES = ["seq_len", "duration_s", "max_gap_s", "mean_gap_s", "error_count",
                    "warning_count", "max_resp_time", "n_api_calls"]


# ------------------------------------------------------------------ shared feature builder
def build_instance_features(parsed: pd.DataFrame, prefix_ratio: float | None = None) -> pd.DataFrame:
    """One row per instance: template counts + simple numeric features.

    Args:
        parsed: output of ParserAgent.
        prefix_ratio: if given (e.g. 0.5) only the first X% of each instance's events are used,
            which simulates looking at an instance *before* it has finished (early warning).
    Returns:
        DataFrame indexed by instance_id with columns run, label, numeric features and tpl_* counts.
    """
    ev = parsed[parsed["instance_id"].notna()].sort_values(["instance_id", "timestamp", "line_no"])
    # an instance whose lifecycle is cut by the start/end of a log file cannot be judged fairly
    bounds = parsed.groupby("run")["timestamp"].agg(["min", "max"])
    full = ev.groupby("instance_id").agg(run=("run", "first"), s=("timestamp", "min"), e=("timestamp", "max"))
    full = full.join(bounds, on="run")
    truncated = (((full["s"] - full["min"]).dt.total_seconds() < 60)
                 | ((full["max"] - full["e"]).dt.total_seconds() < 60)).astype(int)
    if prefix_ratio is not None:
        pos = ev.groupby("instance_id").cumcount()
        size = ev.groupby("instance_id")["instance_id"].transform("size")
        ev = ev[pos < np.ceil(size * prefix_ratio)]

    ev = ev.assign(gap=ev.groupby("instance_id")["timestamp"].diff().dt.total_seconds())
    g = ev.groupby("instance_id")
    feats = pd.DataFrame({
        "run": g["run"].first(),
        "label": g["label"].max(),
        "truncated": truncated,
        "start": g["timestamp"].min(),
        "seq_len": g.size(),
        "duration_s": (g["timestamp"].max() - g["timestamp"].min()).dt.total_seconds(),
        "max_gap_s": g["gap"].max().fillna(0),
        "mean_gap_s": g["gap"].mean().fillna(0),
        "error_count": g["level"].apply(lambda s: s.isin(["ERROR", "CRITICAL"]).sum()),
        "warning_count": g["level"].apply(lambda s: (s == "WARNING").sum()),
        "max_resp_time": g["resp_time"].max().fillna(0),
        "n_api_calls": g["http_method"].count(),
    })
    counts = pd.crosstab(ev["instance_id"], ev["template_id"]).add_prefix("tpl_")
    return feats.join(counts).fillna(0)


def feature_columns(feats: pd.DataFrame) -> list[str]:
    """Model input columns: numeric behaviour features + template counts (no run/time/id columns)."""
    return NUMERIC_FEATURES + [c for c in feats.columns if c.startswith("tpl_")]


class AnomalyAgent:
    """Agent 2: baseline metrics, statistical + ML anomaly detection, evidence for every finding."""

    def __init__(self, z_threshold: float = config.Z_THRESHOLD, window: int = config.ROLLING_WINDOW):
        self.z_threshold = z_threshold
        self.window = window
        self.eval_metrics: dict = {}

    # ------------------------------------------------------------ 1. baseline metrics
    def compute_metrics(self, parsed: pd.DataFrame) -> pd.DataFrame:
        """1-minute metrics per run and service (zero-filled so quiet minutes are visible)."""
        df = parsed.assign(
            is_error=parsed["level"].isin(["ERROR", "CRITICAL"]),
            is_warning=parsed["level"].eq("WARNING"),
            is_non2xx=parsed["status"].notna() & ~parsed["status"].fillna(200).between(200, 299),
            spawn_s=pd.to_numeric(parsed["message"].str.extract(SPAWN_RE)[0]),
        )
        out = []
        for (run, service), grp in df.groupby(["run", "service"]):
            r = grp.set_index("timestamp").resample(config.WINDOW)
            m = pd.DataFrame({
                "log_volume": r.size(),
                "error_count": r["is_error"].sum(),
                "warning_count": r["is_warning"].sum(),
                "non_2xx_count": r["is_non2xx"].sum(),
                "p95_resp_time": r["resp_time"].quantile(0.95),
                "max_spawn_time": r["spawn_s"].max(),
                "labelled_lines": r["label"].sum(),
            })
            m["error_rate"] = (m["error_count"] / m["log_volume"]).fillna(0)
            m = m.reset_index().rename(columns={"timestamp": "window_start"})
            m.insert(0, "service", service)
            m.insert(0, "run", run)
            out.append(m)
        metrics = pd.concat(out, ignore_index=True)
        int_cols = ["log_volume", "error_count", "warning_count", "non_2xx_count", "labelled_lines"]
        metrics[int_cols] = metrics[int_cols].astype(int)
        return metrics

    # ------------------------------------------------------------ 2. statistical detector
    def add_zscores(self, metrics: pd.DataFrame) -> pd.DataFrame:
        """Rolling z-score of each metric against the previous `window` minutes (same run+service)."""
        metrics = metrics.sort_values(["run", "service", "window_start"]).copy()
        grp = metrics.groupby(["run", "service"])
        for m in config.METRICS_TO_SCORE:
            prev = grp[m].transform(lambda s: s.shift(1))
            mean = prev.groupby([metrics["run"], metrics["service"]]).transform(
                lambda s: s.rolling(self.window, min_periods=config.MIN_PERIODS).mean())
            std = prev.groupby([metrics["run"], metrics["service"]]).transform(
                lambda s: s.rolling(self.window, min_periods=config.MIN_PERIODS).std())
            metrics[f"{m}_baseline"] = mean
            metrics[f"{m}_z"] = (metrics[m] - mean) / std.clip(lower=STD_FLOOR[m])
        return metrics

    def _evidence(self, parsed: pd.DataFrame, mask: pd.Series, metric: str) -> list[str]:
        """Pick the raw lines that best explain the triggering metric."""
        sub = parsed[mask]
        if sub.empty:
            return []
        if metric == "max_spawn_time":       # the slow "Took X seconds to spawn" lines
            secs = pd.to_numeric(sub["message"].str.extract(SPAWN_RE)[0])
            sub = sub.assign(_k=-secs.fillna(-1)).sort_values("_k")
        elif metric in ("p95_resp_time", "non_2xx_count"):   # slowest / failed HTTP calls
            bad = sub["status"].notna() & ~sub["status"].fillna(200).between(200, 299)
            sub = sub.assign(_b=~bad, _rt=-sub["resp_time"].fillna(0)).sort_values(["_b", "_rt"])
        else:                                  # errors first, then warnings
            prio = sub["level"].map({"CRITICAL": 0, "ERROR": 0, "WARNING": 1}).fillna(2)
            sub = sub.assign(_p=prio).sort_values(["_p", "timestamp"], kind="stable")
        return [r[:400] for r in sub["raw"].head(config.EVIDENCE_LINES)]

    def detect_windows(self, metrics: pd.DataFrame, parsed: pd.DataFrame) -> pd.DataFrame:
        """Flag windows with z > threshold and label them 'real_anomaly' or 'normal_spike'.

        Rule: a spike in errors / error rate / latency / non-2xx / spawn time = real anomaly.
              a sudden traffic drop (volume < 50 % of baseline, z < -3) = real anomaly (possible outage).
              a spike only in volume or warnings (no error or latency change) = normal spike.
        """
        rows = []
        last = metrics.groupby(["run", "service"])["window_start"].transform("max")
        for i, w in metrics.iterrows():
            hits = {}
            for m in config.METRICS_TO_SCORE:
                z = w[f"{m}_z"]
                if pd.notna(z) and z > self.z_threshold:
                    if m in ("error_count", "error_rate") and w["error_count"] < config.MIN_ABS_ERRORS:
                        continue
                    hits[m] = float(z)
            # traffic suddenly stops = possible outage (skip the partial last minute of a file)
            z = w["log_volume_z"]
            if (pd.notna(z) and z < -self.z_threshold and w["window_start"] != last[i]
                    and w["log_volume"] < config.DROP_RATIO * w["log_volume_baseline"]):
                hits["log_volume_drop"] = float(-z)
            if not hits:
                continue
            top = max(hits, key=hits.get)
            severe = [m for m in hits if m in config.SEVERE_METRICS]
            cls = "real_anomaly" if severe else "normal_spike"
            if severe:
                top = max(severe, key=hits.get)
            start = w["window_start"]
            end = start + pd.Timedelta(config.WINDOW)
            mask = ((parsed["run"] == w["run"]) & (parsed["service"] == w["service"])
                    & (parsed["timestamp"] >= start) & (parsed["timestamp"] < end))
            iid = None
            if top == "max_spawn_time":   # remember which VM was slow, so Agent 3 can link it
                sp = parsed[mask & parsed["message"].str.contains("seconds to spawn", regex=False)]
                secs = pd.to_numeric(sp["message"].str.extract(SPAWN_RE)[0])
                iid = sp.loc[secs.idxmax(), "instance_id"] if len(sp) else None
            col = top.replace("_drop", "")
            rows.append({
                "kind": "window", "run": w["run"], "service": w["service"],
                "window_start": start, "window_end": end, "instance_id": iid,
                "metric": top, "value": float(w[col]), "baseline": float(w[f"{col}_baseline"]),
                "score": round(hits[top], 2), "classification": cls,
                "triggered_metrics": ", ".join(f"{k} (z={v:.1f})" for k, v in hits.items()),
                "label": int(w["labelled_lines"] > 0),
                "evidence": self._evidence(parsed, mask, top),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ 3. ML detector
    def detect_instances(self, parsed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """IsolationForest trained on normal-run instances only; scores every instance."""
        all_feats = build_instance_features(parsed)
        n_trunc = int(all_feats["truncated"].sum())
        feats = all_feats[all_feats["truncated"] == 0].copy()
        log.info("excluded %d instances truncated by the log-file boundary", n_trunc)
        cols = feature_columns(feats)
        train = feats[feats["run"].isin(config.NORMAL_RUNS)]
        model = IsolationForest(n_estimators=config.IFOREST_N_ESTIMATORS, random_state=config.RANDOM_STATE)
        model.fit(train[cols])
        feats["if_score"] = -model.score_samples(feats[cols])          # higher = more abnormal
        threshold = float(np.percentile(feats.loc[train.index, "if_score"], config.IFOREST_THRESHOLD_PCT))
        feats["if_flag"] = (feats["if_score"] > threshold).astype(int)
        config.MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "columns": cols, "threshold": threshold}, config.IFOREST_MODEL_PATH)

        # evaluation against the known labels
        def _eval(df: pd.DataFrame) -> dict:
            y, p = df["label"], df["if_flag"]
            return {"n_instances": int(len(df)), "n_true_anomalies": int(y.sum()),
                    "n_flagged": int(p.sum()),
                    "precision": round(float(precision_score(y, p, zero_division=0)), 3),
                    "recall": round(float(recall_score(y, p, zero_division=0)), 3),
                    "f1": round(float(f1_score(y, p, zero_division=0)), 3),
                    "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(y, p, labels=[0, 1]).tolist()}
        abn = feats[feats["run"] == "abnormal"]
        ranks = abn["if_score"].rank(ascending=False)
        self.eval_metrics = {
            "excluded_truncated_instances": n_trunc,
            "threshold_score": round(threshold, 4),
            "abnormal_run_heldout": _eval(abn),
            "all_instances": _eval(feats),
            "rank_of_labelled_instances_in_abnormal_run": sorted(int(r) for r in ranks[abn["label"] == 1]),
        }

        # robust deviation of each numeric feature vs normal runs -> "what triggered it"
        med = train[NUMERIC_FEATURES].median()
        iqr = (train[NUMERIC_FEATURES].quantile(0.75) - train[NUMERIC_FEATURES].quantile(0.25)).replace(0, 1)
        rows = []
        for iid, f in feats[feats["if_flag"] == 1].iterrows():
            dev = ((f[NUMERIC_FEATURES] - med) / iqr).astype(float)
            top = dev.abs().idxmax()
            inst = parsed[parsed["instance_id"] == iid].sort_values("timestamp")
            gaps = inst["timestamp"].diff().dt.total_seconds()
            i = int(np.nanargmax(gaps.values)) if len(inst) > 1 else 0
            ev = inst.iloc[max(i - 2, 0): i + 3]["raw"].str[:400].tolist()   # lines around the longest gap
            # the anomaly's time = the VM's longest silence (when it got stuck), not when it was created
            gap_start = inst["timestamp"].iloc[max(i - 1, 0)]
            gap_end = inst["timestamp"].iloc[i]
            rows.append({
                "kind": "instance", "run": f["run"],
                "service": inst["service"].mode().iat[0],
                "window_start": gap_start, "window_end": gap_end,
                "instance_id": iid, "metric": top, "value": float(f[top]), "baseline": float(med[top]),
                "score": round(float(f["if_score"]), 3), "classification": "real_anomaly",
                "triggered_metrics": ", ".join(f"{k}={f[k]:.1f} (normal median {med[k]:.1f})"
                                               for k in dev.abs().sort_values(ascending=False).index[:3]),
                "label": int(f["label"]), "evidence": ev,
            })
        scores = feats[["run", "label", "start"] + NUMERIC_FEATURES + ["if_score", "if_flag"]]
        return scores.reset_index(), pd.DataFrame(rows)

    # ------------------------------------------------------------ orchestration
    def run(self, parsed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run both detectors, save metrics/anomalies/instance scores, return them."""
        metrics = self.add_zscores(self.compute_metrics(parsed))
        win = self.detect_windows(metrics, parsed)
        scores, inst = self.detect_instances(parsed)
        anomalies = pd.concat([win, inst], ignore_index=True)
        anomalies = anomalies.sort_values(["run", "window_start"]).reset_index(drop=True)
        anomalies.insert(0, "anomaly_id", [f"A{i + 1:04d}" for i in range(len(anomalies))])

        metrics.to_parquet(config.METRICS_PATH, index=False)
        scores.to_parquet(config.INSTANCE_SCORES_PATH, index=False)
        anomalies.to_parquet(config.ANOMALIES_PARQUET, index=False)
        anomalies.to_json(config.ANOMALIES_JSON, orient="records", date_format="iso", indent=1)

        n_real = int((anomalies["classification"] == "real_anomaly").sum())
        self.eval_metrics["window_detector"] = {
            "windows_scored": int(len(metrics)),
            "windows_flagged": int(len(win)),
            "real_anomalies": int((win["classification"] == "real_anomaly").sum()) if len(win) else 0,
            "normal_spikes": int((win["classification"] == "normal_spike").sum()) if len(win) else 0,
            "by_run": win.groupby(["run", "classification"]).size().unstack(fill_value=0).to_dict("index")
            if len(win) else {},
        }
        config.REPORTS.mkdir(parents=True, exist_ok=True)
        config.ANOMALY_METRICS_PATH.write_text(json.dumps(self.eval_metrics, indent=2, default=str))
        log.info("%d windows scored -> %d flagged (%d real anomalies, %d normal spikes)",
                 len(metrics), len(win), self.eval_metrics["window_detector"]["real_anomalies"],
                 self.eval_metrics["window_detector"]["normal_spikes"])
        log.info("IsolationForest flagged %d instances; held-out abnormal run P=%.2f R=%.2f F1=%.2f",
                 len(inst), self.eval_metrics["abnormal_run_heldout"]["precision"],
                 self.eval_metrics["abnormal_run_heldout"]["recall"],
                 self.eval_metrics["abnormal_run_heldout"]["f1"])
        log.info("total anomaly records: %d (%d real)", len(anomalies), n_real)
        return metrics, anomalies, scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    AnomalyAgent().run(pd.read_parquet(config.PARSED_PATH))
