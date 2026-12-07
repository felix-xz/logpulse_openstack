"""Agent 3 - CorrelationAgent: groups related anomalies into incidents and finds the root-cause service.

Linking rules:
  * anomalies (same run) whose time ranges are within +/- CORRELATION_WINDOW_S seconds -> same incident
  * log lines are pulled into the incident timeline when they share an instance_id or request_id with
    the anomalous events (this is how one request is followed api -> scheduler -> compute)
"""
from __future__ import annotations

import json
import logging

import pandas as pd

import config

log = logging.getLogger("CorrelationAgent")
MAX_TIMELINE = 40


class CorrelationAgent:
    """Agent 3: anomalies -> incidents with ordered timeline, root-cause candidate and context."""

    def __init__(self, window_s: int = config.CORRELATION_WINDOW_S):
        self.window = pd.Timedelta(seconds=window_s)

    def _group(self, anomalies: pd.DataFrame) -> list[pd.DataFrame]:
        """Merge anomalies whose [start - w, end + w] intervals overlap (per run)."""
        groups = []
        for _, a in anomalies.sort_values(["run", "window_start"]).groupby("run"):
            current, cur_end = [], None
            for idx, row in a.iterrows():
                if current and row["window_start"] - self.window <= cur_end:
                    current.append(idx)
                    cur_end = max(cur_end, row["window_end"] + self.window)
                else:
                    if current:
                        groups.append(anomalies.loc[current])
                    current, cur_end = [idx], row["window_end"] + self.window
            if current:
                groups.append(anomalies.loc[current])
        return groups

    def _timeline(self, parsed_run: pd.DataFrame, grp: pd.DataFrame) -> pd.DataFrame:
        """Events of the incident: lines of the anomalous instances, their requests, and errors/warnings."""
        start = grp["window_start"].min() - self.window
        end = grp["window_end"].max() + self.window
        span = parsed_run[(parsed_run["timestamp"] >= start) & (parsed_run["timestamp"] <= end)]
        iids = set(grp["instance_id"].dropna())
        rids = set(parsed_run.loc[parsed_run["instance_id"].isin(iids), "request_id"].dropna())
        rids -= self._shared_rids(parsed_run)   # periodic-task ids are shared by many VMs -> not a real link
        win_services = set(grp.loc[grp["kind"] == "window", "service"])
        keep = (span["instance_id"].isin(iids) | span["request_id"].isin(rids)
                | span["level"].isin(["ERROR", "CRITICAL"]))
        ev = span[keep]
        if ev.empty:  # e.g. a pure latency spike: show the slowest API calls in the anomalous windows
            ev = span[span["service"].isin(win_services)].nlargest(10, "resp_time").sort_values("timestamp")
        if len(ev) > MAX_TIMELINE:  # keep the most important lines: errors first, then instance lines
            prio = ev["level"].map({"CRITICAL": 0, "ERROR": 0, "WARNING": 1}).fillna(2)
            ev = ev.assign(_p=prio).sort_values(["_p", "timestamp"]).head(MAX_TIMELINE).sort_values("timestamp")
        return ev

    @staticmethod
    def _shared_rids(parsed_run: pd.DataFrame) -> set[str]:
        """Request ids that touch more than one VM (periodic tasks); they must not link events."""
        n = parsed_run.dropna(subset=["request_id", "instance_id"]).groupby("request_id")["instance_id"].nunique()
        return set(n[n > 1].index)

    @staticmethod
    def _priority(grp: pd.DataFrame) -> str:
        """High = several anomalies, several services or a very strong statistical spike; else Medium."""
        strong = ((grp["kind"] == "window") & (grp["score"] >= 10)).any()
        if len(grp) >= 2 or grp["service"].nunique() > 1 or strong:
            return "High"
        return "Medium"

    @staticmethod
    def _root_cause(grp: pd.DataFrame) -> tuple[str, str]:
        """Root-cause candidate = service with the earliest anomaly (upstream wins ties).

        Service-level (window) anomalies are preferred over VM-level ones: a slow VM is usually a
        *symptom* of a service problem, so it should not out-vote the service signal.
        """
        order = {s: i for i, s in enumerate(config.CONTEXT["service_order"])}
        has_window = (grp["kind"] == "window").any()
        cand = grp[grp["kind"] == "window"] if has_window else grp
        first = cand.assign(_o=cand["service"].map(order)).sort_values(["window_start", "_o"]).iloc[0]
        services = grp["service"].unique().tolist()
        others = [s for s in services if s != first["service"]]
        if not others:
            why = (f"{first['service']} is the only service with anomalies in this incident "
                   f"(first at {first['window_start']:%H:%M:%S}, trigger: {first['metric']}).")
        else:
            later = cand[cand["service"] != first["service"]]["window_start"].min()
            if pd.notna(later):
                lead = f", {(later - first['window_start']).total_seconds():.0f}s before {', '.join(others)}"
            else:
                lead = f"; {', '.join(others)} only have VM-level symptoms"
            why = (f"{first['service']} showed the first service-level anomaly ({first['metric']}) at "
                   f"{first['window_start']:%H:%M:%S}{lead}.")
        return first["service"], why

    def run(self, parsed: pd.DataFrame, anomalies: pd.DataFrame) -> list[dict]:
        """Build incidents from the real anomalies (normal spikes are ignored) and save incidents.json."""
        real = anomalies[anomalies["classification"] == "real_anomaly"]
        incidents = []
        by_run = {r: p for r, p in parsed.groupby("run")}
        for grp in self._group(real):
            run = grp["run"].iat[0]
            ev = self._timeline(by_run[run], grp)
            root, why = self._root_cause(grp)
            deps = config.CONTEXT["dependencies"]
            upstream = [s for s, callees in deps.items() if root in callees]
            incidents.append({
                "run": run,
                "start": grp["window_start"].min().isoformat(),
                "end": grp["window_end"].max().isoformat(),
                "services": sorted(grp["service"].unique().tolist()),
                "anomaly_ids": grp["anomaly_id"].tolist(),
                "n_anomalies": int(len(grp)),
                "instance_ids": sorted(grp["instance_id"].dropna().unique().tolist()),
                "request_ids": sorted(ev["request_id"].dropna().unique().tolist())[:20],
                "triggers": grp["metric"].unique().tolist(),
                "max_score": float(grp["score"].max()),
                "priority": self._priority(grp),
                "contains_labelled_failure": bool(grp["label"].max()),
                "root_cause_service": root,
                "root_cause_reason": why,
                "impacted_upstream": upstream,
                "context": {"environment": config.CONTEXT["environment"],
                            "version": config.CONTEXT["version"],
                            "dependencies": deps},
                "timeline": [{"time": t.timestamp.isoformat(), "service": t.service, "level": t.level,
                              "template_id": t.template_id, "template": t.template,
                              "instance_id": t.instance_id, "request_id": t.request_id,
                              "message": str(t.message)[:300]}
                             for t in ev.itertuples()],
            })
        incidents.sort(key=lambda i: (i["run"], i["start"]))
        for k, inc in enumerate(incidents):
            inc["incident_id"] = f"INC-{k + 1:03d}"
        incidents = [{"incident_id": i.pop("incident_id"), **i} for i in incidents]
        config.INCIDENTS_PATH.write_text(json.dumps(incidents, indent=1, default=str))
        log.info("%d real anomalies -> %d incidents (%d multi-service, %d contain a labelled failure)",
                 len(real), len(incidents), sum(len(i["services"]) > 1 for i in incidents),
                 sum(i["contains_labelled_failure"] for i in incidents))
        return incidents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    CorrelationAgent().run(pd.read_parquet(config.PARSED_PATH), pd.read_parquet(config.ANOMALIES_PARQUET))
