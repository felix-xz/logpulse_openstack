"""Agent 4 - PredictionAgent: early-warning failure prediction per VM + trend forecasting per service.

* Per VM: features from ONLY the first 50 % of its events (the VM is still being built), so a
  "failure" prediction is made before the lifecycle - and any visible outcome - is complete.
* Per service: a linear trend on the last N one-minute windows estimates the time until a
  metric crosses its threshold.
"""
from __future__ import annotations

import json
import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import config  # noqa: E402
from agents.anomaly_agent import NUMERIC_FEATURES, build_instance_features, feature_columns  # noqa: E402

log = logging.getLogger("PredictionAgent")


def risk_level(p: float) -> str:
    """High >= 0.7, Medium 0.4-0.7, Low < 0.4 (cut-offs in config.py)."""
    return "High" if p >= config.RISK_HIGH else "Medium" if p >= config.RISK_MEDIUM else "Low"


def _scores(y, prob, thr: float = 0.5) -> dict:
    """Standard classification metrics at a probability threshold."""
    pred = (prob >= thr).astype(int)
    return {"precision": round(float(precision_score(y, pred, zero_division=0)), 3),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 3),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 3),
            "roc_auc": round(float(roc_auc_score(y, prob)), 3) if len(set(y)) > 1 else None,
            "avg_precision": round(float(average_precision_score(y, prob)), 3) if len(set(y)) > 1 else None,
            "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


class PredictionAgent:
    """Agent 4: RandomForest early-warning model, leakage check, risk table and trend forecasts."""

    def __init__(self, prefix_ratio: float = config.PREFIX_RATIO):
        self.prefix_ratio = prefix_ratio
        self.report: dict = {}

    @staticmethod
    def _rf() -> RandomForestClassifier:
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                      random_state=config.RANDOM_STATE, n_jobs=-1)

    @staticmethod
    def _lr():
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                                  C=0.1))

    # ------------------------------------------------------------ leakage check
    def leakage_check(self, feats: pd.DataFrame, cols: list[str], cv) -> dict:
        """Do our features secretly identify the *run* (normal vs abnormal file) instead of the failure?

        1. Train a model to predict "is this VM from the abnormal run?" from our features.
           AUC ~ 0.5 = features carry no run fingerprint. AUC ~ 1.0 = leakage risk.
        2. Repeat with deliberately leaky features (start time, pid) to show what leakage looks like.
        3. Train/test the failure model only inside the abnormal run (same run for both classes).
        """
        is_abn = (feats["run"] == "abnormal").astype(int)
        cv_run = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        p_clean = cross_val_predict(self._rf(), feats[cols], is_abn, cv=cv_run, method="predict_proba")[:, 1]
        leaky = feats[cols].assign(start_epoch=feats["start"].astype("int64") // 10**9,
                                   start_hour=feats["start"].dt.hour + feats["start"].dt.minute / 60)
        p_leaky = cross_val_predict(self._rf(), leaky, is_abn, cv=cv_run, method="predict_proba")[:, 1]
        rf_leaky = self._rf().fit(leaky, feats["label"])
        imp = pd.Series(rf_leaky.feature_importances_, index=leaky.columns).sort_values(ascending=False)

        abn = feats[feats["run"] == "abnormal"]
        n_pos = int(abn["label"].sum())
        cv_abn = StratifiedKFold(n_splits=min(config.CV_FOLDS, n_pos), shuffle=True,
                                 random_state=config.RANDOM_STATE)
        p_abn = cross_val_predict(self._rf(), abn[cols], abn["label"], cv=cv_abn, method="predict_proba")[:, 1]
        return {
            "run_identification_auc_with_our_features": round(float(roc_auc_score(is_abn, p_clean)), 3),
            "run_identification_auc_with_leaky_time_features": round(float(roc_auc_score(is_abn, p_leaky)), 3),
            "leaky_feature_importance_rank": {c: int(list(imp.index).index(c)) + 1
                                              for c in ["start_epoch", "start_hour"]},
            "leaky_top5_features": imp.head(5).round(3).to_dict(),
            "abnormal_run_only_cv": _scores(abn["label"].values, p_abn),
            "excluded_feature_types": ["timestamps / time of day", "run name / source file", "request ids",
                                       "instance ids", "pid", "line numbers", "HTTP response length"],
        }

    # ------------------------------------------------------------ real-time stall watchdog
    @staticmethod
    def stall_watchdog(parsed: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Early-warning rule learned from normal runs: alert if a VM is still not started
        `threshold` seconds after "Creating image" (threshold = slowest normal step + margin).

        Because it only needs the clock to pass the threshold, it fires *while* the VM is stuck,
        before the slow spawn finishes.
        """
        ev = parsed[parsed["instance_id"].notna()]

        def first(txt: str) -> pd.Series:
            return ev[ev["message"].str.contains(txt, regex=False)].groupby("instance_id")["timestamp"].min()

        created, started, spawned = first("Creating image"), first("VM Started"), first("seconds to spawn")
        info = ev.groupby("instance_id").agg(run=("run", "first"), label=("label", "max"))
        info["stall_s"] = (started - created).dt.total_seconds()
        normal = info[info["run"].isin(config.NORMAL_RUNS)]["stall_s"].dropna()
        thr = float(normal.max() + config.STALL_MARGIN_S)
        info["stall_alert"] = (info["stall_s"] > thr).astype(int)
        alert_time = created + pd.Timedelta(seconds=thr)
        info["alert_lead_s"] = ((spawned - alert_time).dt.total_seconds()).where(info["stall_alert"] == 1).round(1)
        abn = info[info["run"] == "abnormal"]
        tp = int(((abn["stall_alert"] == 1) & (abn["label"] == 1)).sum())
        fp = int(((abn["stall_alert"] == 1) & (abn["label"] == 0)).sum())
        fn = int(((abn["stall_alert"] == 0) & (abn["label"] == 1)).sum())
        summary = {"rule": f"alert if 'VM Started' not seen {thr:.1f}s after 'Creating image'",
                   "threshold_s": round(thr, 2), "normal_step_median_s": round(float(normal.median()), 2),
                   "normal_step_max_s": round(float(normal.max()), 2),
                   "abnormal_run": {"TP": tp, "FP": fp, "FN": fn,
                                    "false_positive_ids": abn[(abn["stall_alert"] == 1) & (abn["label"] == 0)].index.tolist()},
                   "alerts_in_normal_runs": int(info[info["run"].isin(config.NORMAL_RUNS)]["stall_alert"].sum()),
                   "lead_time_s_before_spawn_completes": info.loc[info["label"] == 1, "alert_lead_s"].round(1).to_dict()}
        return info[["stall_s", "stall_alert", "alert_lead_s"]], summary

    # ------------------------------------------------------------ trend forecasting
    @staticmethod
    def _trend(y: np.ndarray, threshold: float) -> dict:
        """Fit y = a + b*t on the last N windows; estimate minutes until the threshold is crossed."""
        t = np.arange(len(y))
        ok = ~np.isnan(y)
        if ok.sum() < 3:
            return {"slope_per_min": None, "current": None, "minutes_to_threshold": None, "status": "not enough data"}
        b, a = np.polyfit(t[ok], y[ok], 1)
        now = a + b * t[-1]
        if now >= threshold:
            status, ttt = "above threshold", 0.0
        elif b > 1e-9:
            ttt = float((threshold - now) / b)
            status = "rising" if ttt <= 60 else "rising slowly"
        else:
            status, ttt = "stable / falling", None
        return {"slope_per_min": round(float(b), 5), "current": round(float(now), 4),
                "minutes_to_threshold": None if ttt is None else round(ttt, 1), "status": status}

    def forecast(self, metrics: pd.DataFrame, incidents: list[dict]) -> dict:
        """Latest trend per run/service/metric, plus a back-test on the windows before each incident."""
        n = config.TREND_LAST_N
        latest = []
        for (run, svc), g in metrics.sort_values("window_start").groupby(["run", "service"]):
            for m, thr in config.TREND_THRESHOLDS.items():
                y = g[m].values[-n:].astype(float)
                if np.all(np.isnan(y)):
                    continue
                latest.append({"run": run, "service": svc, "metric": m, "threshold": thr,
                               "window_end": str(g["window_start"].iloc[-1]), **self._trend(y, thr)})
        pre = []
        for inc in incidents:
            if inc["priority"] != "High":
                continue
            start = pd.Timestamp(inc["start"]).floor("min")
            svc = inc["root_cause_service"]
            g = metrics[(metrics["run"] == inc["run"]) & (metrics["service"] == svc)
                        & (metrics["window_start"] < start)].sort_values("window_start").tail(n)
            for m, thr in config.TREND_THRESHOLDS.items():
                y = g[m].values.astype(float)
                if len(y) and not np.all(np.isnan(y)):
                    pre.append({"incident_id": inc["incident_id"], "run": inc["run"], "service": svc,
                                "metric": m, "threshold": thr, **self._trend(y, thr)})
        return {"last_n_windows": n, "latest": latest, "pre_incident_backtest": pre}

    # ------------------------------------------------------------ plots
    @staticmethod
    def _plots(cm_test, cm_oof, importances: pd.Series) -> None:
        config.FIGURES.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for ax, cm, title in zip(axes, [cm_test, cm_oof], ["Hold-out test set (30 %)", "Cross-validated (all VMs)"]):
            ax.imshow(np.log1p(cm), cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=14,
                        color="white" if np.log1p(v) > np.log1p(cm).max() / 2 else "#191919")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred normal", "pred failure"],
                   yticklabels=["normal", "failure"], title=title)
            ax.grid(False)
        fig.suptitle("RandomForest early-warning model - confusion matrices")
        fig.tight_layout()
        fig.savefig(config.FIGURES / "06_confusion_matrix.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

        top = importances[importances > 0.001].head(12)[::-1]
        tpl = pd.read_csv(config.TEMPLATES_PATH).set_index("template_id")["template"]
        names = [f"{c} ({tpl.get(c[4:], '')[:38].replace('[instance: <*>] ', '')})" if c.startswith("tpl_") else c
                 for c in top.index]
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(top) + 1.2))
        ax.barh(names, top.values, color="#257de0", height=0.6)
        ax.set(title="RandomForest feature importance (features with importance > 0)", xlabel="importance")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(config.FIGURES / "07_feature_importance.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------ main
    def run(self, parsed: pd.DataFrame, metrics: pd.DataFrame, incidents: list[dict]) -> tuple[pd.DataFrame, dict]:
        """Train, evaluate, check leakage, predict risk per VM, forecast trends; save everything."""
        feats = build_instance_features(parsed, prefix_ratio=self.prefix_ratio)
        feats = feats[feats["truncated"] == 0]
        cols = feature_columns(feats)
        X, y = feats[cols], feats["label"].values
        n_pos = int(y.sum())
        log.info("%d VMs, %d labelled failures, %d features (first %.0f%% of events only)",
                 len(feats), n_pos, len(cols), 100 * self.prefix_ratio)

        # 1) stratified hold-out split
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                                  random_state=config.RANDOM_STATE)
        rf = self._rf().fit(X_tr, y_tr)
        lr = self._lr().fit(X_tr, y_tr)
        test = {"n_test": int(len(y_te)), "n_failures_in_test": int(y_te.sum()),
                "random_forest": _scores(y_te, rf.predict_proba(X_te)[:, 1]),
                "logistic_regression": _scores(y_te, lr.predict_proba(X_te)[:, 1])}

        # 2) stratified k-fold CV (k reduced to the number of failures so every fold has one)
        k = min(config.CV_FOLDS, n_pos)
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=config.RANDOM_STATE)
        oof_rf = cross_val_predict(self._rf(), X, y, cv=cv, method="predict_proba")[:, 1]
        oof_lr = cross_val_predict(self._lr(), X, y, cv=cv, method="predict_proba")[:, 1]
        fold_f1 = {"random_forest": [], "logistic_regression": []}
        for _, te in cv.split(X, y):
            fold_f1["random_forest"].append(round(float(f1_score(y[te], oof_rf[te] >= 0.5, zero_division=0)), 3))
            fold_f1["logistic_regression"].append(round(float(f1_score(y[te], oof_lr[te] >= 0.5, zero_division=0)), 3))
        ranks = pd.Series(oof_rf).rank(ascending=False, method="min")[y == 1].astype(int).tolist()
        cvres = {"k_folds": k, "note": f"k = min(5, number of failures = {n_pos}) so every fold contains a failure",
                 "random_forest": {**_scores(y, oof_rf), "fold_f1": fold_f1["random_forest"],
                                   "mean_fold_f1": round(float(np.mean(fold_f1["random_forest"])), 3)},
                 "logistic_regression": {**_scores(y, oof_lr), "fold_f1": fold_f1["logistic_regression"],
                                         "mean_fold_f1": round(float(np.mean(fold_f1["logistic_regression"])), 3)},
                 "rank_of_failures_by_rf_probability": sorted(ranks)}

        # 3) leakage check + "how early can we predict?" (CV F1 for different prefix ratios)
        leak = self.leakage_check(feats, cols, cv)
        sens = {}
        for ratio in config.PREFIX_SENSITIVITY:
            f2 = build_instance_features(parsed, prefix_ratio=ratio)
            f2 = f2[f2["truncated"] == 0]
            c2 = feature_columns(f2)
            p2 = cross_val_predict(self._rf(), f2[c2], f2["label"].values, cv=cv, method="predict_proba")[:, 1]
            sc = _scores(f2["label"].values, p2)
            sens[str(ratio)] = {"events_seen_of_28": int(np.ceil(28 * ratio)), "f1": sc["f1"],
                                "precision": sc["precision"], "recall": sc["recall"], "roc_auc": sc["roc_auc"]}

        # 4) final model on all data -> importances; out-of-fold probabilities -> risk table
        final = self._rf().fit(X, y)
        imp = pd.Series(final.feature_importances_, index=cols).sort_values(ascending=False)
        config.MODELS.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": final, "columns": cols, "prefix_ratio": self.prefix_ratio}, config.RF_MODEL_PATH)

        normal = feats[feats["run"].isin(config.NORMAL_RUNS)]
        med = normal[cols].median()
        spread = (normal[cols].quantile(0.75) - normal[cols].quantile(0.25)).replace(0, np.nan)
        spread = spread.fillna(normal[cols].std().replace(0, 1)).fillna(1)
        dev = ((X - med) / spread).abs() * imp.reindex(cols).values   # importance-weighted deviation
        top_feats = []
        for iid in X.index:
            d = dev.loc[iid].sort_values(ascending=False).head(3)
            top_feats.append("; ".join(f"{c}={X.at[iid, c]:.1f} (normal {med[c]:.1f})" for c in d.index if d[c] > 0)
                             or "no feature deviates from normal")
        preds = pd.DataFrame({
            "instance_id": X.index, "run": feats["run"].values, "start": feats["start"].values,
            "label": y, "failure_probability": oof_rf.round(3),
            "baseline_lr_probability": oof_lr.round(3),
            "risk_level": [risk_level(p) for p in oof_rf], "top_features": top_feats,
            **{c: feats[c].values for c in NUMERIC_FEATURES},
        }).sort_values("failure_probability", ascending=False)

        # 5) real-time stall watchdog (early warning while the VM is stuck)
        wd, wd_summary = self.stall_watchdog(parsed)
        preds = preds.merge(wd, left_on="instance_id", right_index=True, how="left")
        # lead of the 50 %-prefix model: time from the last event it sees to the end of the VM lifecycle
        ev = parsed[parsed["instance_id"].isin(preds.loc[preds["label"] == 1, "instance_id"])]
        ev = ev.sort_values(["instance_id", "timestamp"])
        pos, size = ev.groupby("instance_id").cumcount(), ev.groupby("instance_id")["instance_id"].transform("size")
        seen = ev[pos < np.ceil(size * self.prefix_ratio)].groupby("instance_id")["timestamp"].max()
        prefix_lead = (ev.groupby("instance_id")["timestamp"].max() - seen).dt.total_seconds().round(1).to_dict()

        # 6) trend forecasting
        fc = self.forecast(metrics, incidents)

        self._plots(np.array(test["random_forest"]["confusion_matrix [[TN,FP],[FN,TP]]"]),
                    np.array(cvres["random_forest"]["confusion_matrix [[TN,FP],[FN,TP]]"]), imp)
        self.report = {
            "setup": {"prefix_ratio": self.prefix_ratio, "n_instances": int(len(feats)), "n_failures": n_pos,
                      "n_features": len(cols), "excluded_truncated": "VMs cut by log-file boundaries"},
            "holdout_test": test, "cross_validation": cvres, "leakage_check": leak,
            "prefix_sensitivity_cv": sens,
            "prefix_model_lead_time_s_before_lifecycle_end": prefix_lead,
            "stall_watchdog": wd_summary,
            "feature_importance_top10": imp.head(10).round(4).to_dict(),
            "risk_counts": preds["risk_level"].value_counts().to_dict(),
            "risk_counts_by_run": preds.groupby(["run", "risk_level"]).size().unstack(fill_value=0).to_dict("index"),
        }
        preds.to_parquet(config.PREDICTIONS_PATH, index=False)
        config.FORECASTS_PATH.write_text(json.dumps(fc, indent=1, default=str))
        config.MODEL_METRICS_PATH.write_text(json.dumps(self.report, indent=2, default=str))

        r = cvres["random_forest"]
        log.info("hold-out RF F1=%.2f (LR F1=%.2f); %d-fold CV RF P=%.2f R=%.2f F1=%.2f AUC=%.3f (LR F1=%.2f)",
                 test["random_forest"]["f1"], test["logistic_regression"]["f1"], k, r["precision"], r["recall"],
                 r["f1"], r["roc_auc"], cvres["logistic_regression"]["f1"])
        log.info("leakage check: run-identification AUC %.3f with our features vs %.3f with time features",
                 leak["run_identification_auc_with_our_features"],
                 leak["run_identification_auc_with_leaky_time_features"])
        log.info("risk table: %s", self.report["risk_counts"])
        log.info("stall watchdog (%s): TP=%d FP=%d FN=%d, lead %s s", wd_summary["rule"],
                 wd_summary["abnormal_run"]["TP"], wd_summary["abnormal_run"]["FP"], wd_summary["abnormal_run"]["FN"],
                 sorted(wd_summary["lead_time_s_before_spawn_completes"].values()))
        log.info("trend forecasts: %d latest, %d pre-incident back-tests",
                 len(fc["latest"]), len(fc["pre_incident_backtest"]))
        return preds, self.report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    PredictionAgent().run(pd.read_parquet(config.PARSED_PATH), pd.read_parquet(config.METRICS_PATH),
                          json.loads(config.INCIDENTS_PATH.read_text()))
