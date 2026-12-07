"""Agent 5 - AdvisorAgent: turns the other agents' outputs into explanations and recommendations.

* explain(target)  -> root cause, evidence (log lines, metrics, prediction), playbook actions,
                      confidence, expected impact. Fully rule-based (no LLM needed).
* ask(question)    -> natural-language answer. Sends a compact JSON evidence pack to Gemini
                      (google-genai) with the instruction to answer ONLY from that evidence.
                      Falls back to a rule-based answer if there is no API key or the call fails,
                      so the demo never breaks.
"""
from __future__ import annotations

import json
import logging
import os

import pandas as pd
from dotenv import load_dotenv

import config
from playbook import PLAYBOOK, match_playbook

log = logging.getLogger("AdvisorAgent")
load_dotenv(config.ROOT / ".env")

SYSTEM_PROMPT = """You are LogPulse Advisor, an SRE assistant for an OpenStack (Nova) lab environment.
Answer ONLY from the JSON evidence you are given. Do not invent services, numbers, log lines or causes.
Cite the evidence you use: incident ids (INC-xxx), anomaly ids (Axxxx), VM ids (first 8 chars),
metric values vs baseline, and short quotes of log lines.
If the evidence does not contain the answer, say so plainly.
Be concise: at most ~150 words, use short bullet points, and end with a recommended next action
taken from the playbook entries in the evidence."""


class AdvisorAgent:
    """Agent 5: explanations, recommendations and Q&A on top of the pipeline outputs."""

    def __init__(self):
        self.anomalies = pd.read_parquet(config.ANOMALIES_PARQUET)
        self.incidents: list[dict] = json.loads(config.INCIDENTS_PATH.read_text())
        self.predictions = pd.read_parquet(config.PREDICTIONS_PATH)
        self.forecasts = json.loads(config.FORECASTS_PATH.read_text())
        self.model_metrics = json.loads(config.MODEL_METRICS_PATH.read_text())
        self.metrics = pd.read_parquet(config.METRICS_PATH)
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model = os.getenv("GEMINI_MODEL", "").strip() or config.GEMINI_DEFAULT_MODEL

    # ------------------------------------------------------------ helpers
    def ranked_incidents(self, run: str | None = None) -> list[dict]:
        """Most important incidents first: High priority, multi-service, more anomalies, labelled run first."""
        inc = [i for i in self.incidents if run in (None, i["run"])]
        return sorted(inc, key=lambda i: (i["priority"] != "High", -len(i["services"]), -i["n_anomalies"],
                                          i["run"] != "abnormal", i["start"]))

    def _incident_of(self, instance_id: str) -> dict | None:
        return next((i for i in self.incidents if instance_id in i["instance_ids"]), None)

    @staticmethod
    def _confidence(prob: float | None, z: float | None) -> dict:
        """Confidence = model probability if we have one, else the detector z-score."""
        if prob is not None:
            lvl = "High" if prob >= config.RISK_HIGH else "Medium" if prob >= config.RISK_MEDIUM else "Low"
            return {"level": lvl, "value": round(float(prob), 3), "source": "RandomForest failure probability"}
        if z is not None:
            lvl = "High" if z >= 10 else "Medium" if z >= 5 else "Low"
            return {"level": lvl, "value": round(float(z), 1), "source": "statistical detector z-score"}
        return {"level": "Low", "value": None, "source": "no score available"}

    def _actions(self, keys: list[str], confidence: dict) -> list[dict]:
        return [{"pattern": k, "title": PLAYBOOK[k]["title"], "action": PLAYBOOK[k]["action"],
                 "why": PLAYBOOK[k]["explanation"], "expected_recovery": PLAYBOOK[k]["expected_recovery"],
                 "confidence": confidence, "confidence_source": PLAYBOOK[k]["confidence_source"]} for k in keys]

    # ------------------------------------------------------------ explain
    def explain(self, target: str | dict) -> dict:
        """Explain an incident (id 'INC-xxx' or dict) or a VM (instance id)."""
        if isinstance(target, dict):
            target = target.get("incident_id") or target.get("instance_id")
        if str(target).startswith("INC-"):
            return self._explain_incident(next(i for i in self.incidents if i["incident_id"] == target))
        return self._explain_instance(str(target))

    def _explain_incident(self, inc: dict) -> dict:
        an = self.anomalies[self.anomalies["anomaly_id"].isin(inc["anomaly_ids"])].sort_values("window_start")
        root = inc["root_cause_service"]
        root_an = an[an["service"] == root]          # the anomalies that point at the root cause
        win = root_an[root_an["kind"] == "window"]
        preds = self.predictions[self.predictions["instance_id"].isin(inc["instance_ids"])]
        prob = float(preds["failure_probability"].max()) if len(preds) else None
        # confidence: model probability when the root cause is VM-level, detector z-score otherwise
        if len(win) and (root != "nova-compute" or prob is None or prob < config.RISK_MEDIUM):
            conf = self._confidence(None, float(win["score"].max()))
        else:
            conf = self._confidence(prob, float(win["score"].max()) if len(win) else None)

        text = " ".join(t["message"] for t in inc["timeline"]) + " " + " ".join(
            " ".join(e) for e in an["evidence"])
        pb_metrics = (win if len(win) else root_an)["metric"].tolist()   # service-level signals first
        keys = match_playbook(text, pb_metrics, root)

        key_lines = [f"{t['time'][11:23]} {t['service']} {t['level']} {t['message'][:160]}"
                     for t in inc["timeline"] if t["level"] in ("ERROR", "CRITICAL")][:4]
        for e in an["evidence"]:
            for line in list(e)[:3]:
                if len(key_lines) < 7 and line[:200] not in key_lines:
                    key_lines.append(line[:200])
        metric_ev = [f"{r.anomaly_id} {r.service} {r.metric} = {r.value:.2f} vs baseline {r.baseline:.2f} "
                     f"({'z' if r.kind == 'window' else 'IF score'} {r.score})" for r in an.itertuples()]
        pred_ev = [f"VM {p.instance_id[:8]}: failure probability {p.failure_probability:.2f} ({p.risk_level})"
                   + (f", stall alert {p.alert_lead_s:.0f}s before spawn finished" if p.stall_alert == 1 else "")
                   for p in preds.itertuples()]

        callers = inc["impacted_upstream"]
        impact = []
        if inc["instance_ids"]:
            impact.append(f"{len(inc['instance_ids'])} VM(s) affected - slow or failed provisioning for users")
        if "log_volume_drop" in inc["triggers"]:
            impact.append("API traffic stopped - users cannot create or manage VMs (outage)")
        if callers:
            impact.append(f"callers of {root} ({', '.join(callers)}) see slow or failed requests")
        if "error_count" in inc["triggers"]:
            impact.append("periodic compute task failing; unmanaged disk/image cache may fill the host over time")
        summary = (f"{inc['incident_id']} ({inc['run']}, {inc['start'][:19].replace('T', ' ')}): "
                   f"{inc['n_anomalies']} {'anomaly' if inc['n_anomalies'] == 1 else 'anomalies'} on "
                   f"{', '.join(inc['services'])}. Likely root cause: {root} - "
                   f"{inc['root_cause_reason']} Recommended: {PLAYBOOK[keys[0]]['title']} -> {PLAYBOOK[keys[0]]['action']}")
        return {"target": inc["incident_id"], "type": "incident", "summary": summary,
                "root_cause": {"service": root, "reason": inc["root_cause_reason"]},
                "evidence": {"log_lines": key_lines, "metrics": metric_ev, "prediction": pred_ev},
                "recommended_actions": self._actions(keys, conf), "confidence": conf,
                "expected_impact": "; ".join(impact) or f"degraded {root}",
                "contains_labelled_failure": inc["contains_labelled_failure"]}

    def _explain_instance(self, iid: str) -> dict:
        row = self.predictions[self.predictions["instance_id"].str.startswith(iid)]
        if row.empty:
            return {"target": iid, "type": "instance", "summary": f"No prediction for VM {iid} (unknown or truncated)."}
        p = row.iloc[0]
        an = self.anomalies[self.anomalies["instance_id"] == p["instance_id"]]
        inc = self._incident_of(p["instance_id"])
        conf = self._confidence(float(p["failure_probability"]), None)
        metrics_used = ["instance_failure_probability"] + (["stall_alert"] if p["stall_alert"] == 1 else [])
        keys = match_playbook(" ".join(" ".join(e) for e in an["evidence"]), metrics_used + an["metric"].tolist(),
                              "nova-compute") if p["risk_level"] != "Low" else []
        lines = [line[:200] for e in an["evidence"] for line in e][:6]
        stall = (f"'Creating image -> VM started' took {p['stall_s']:.1f}s (normal ~13s)."
                 if pd.notna(p["stall_s"]) else "")
        summary = (f"VM {p['instance_id'][:8]} ({p['run']}): failure probability {p['failure_probability']:.2f} "
                   f"-> {p['risk_level']} risk. Main signals: {p['top_features']}. {stall}"
                   + (f" The stall watchdog fired {p['alert_lead_s']:.0f}s before the spawn finished."
                      if p["stall_alert"] == 1 else ""))
        return {"target": p["instance_id"], "type": "instance", "summary": summary,
                "root_cause": {"service": "nova-compute",
                               "reason": f"VM build stalled on the compute host: {stall}" if stall else "n/a"},
                "evidence": {"log_lines": lines, "metrics": [p["top_features"]],
                             "prediction": [f"failure probability {p['failure_probability']:.2f} "
                                            f"(baseline logistic regression {p['baseline_lr_probability']:.2f})"]},
                "recommended_actions": self._actions(keys, conf) if keys else [],
                "confidence": conf,
                "expected_impact": ("VM provisioning delayed; user may time out waiting for ACTIVE"
                                    if p["risk_level"] != "Low" else "none expected"),
                "incident": inc["incident_id"] if inc else None,
                "label": int(p["label"])}

    # ------------------------------------------------------------ Q&A
    def build_context(self, run: str | None = None) -> dict:
        """Compact JSON evidence pack for the LLM (kept small on purpose)."""
        a = self.anomalies[self.anomalies["classification"] == "real_anomaly"]
        m = self.metrics
        if run:
            a, m = a[a["run"] == run], m[m["run"] == run]
        top_a = a.sort_values("score", ascending=False).groupby("kind").head(6)
        health = m.groupby("service").agg(lines=("log_volume", "sum"), errors=("error_count", "sum"),
                                          p95_latency_median=("p95_resp_time", "median"),
                                          p95_latency_max=("p95_resp_time", "max")).round(3)
        health["real_anomalies"] = a.groupby("service").size().reindex(health.index, fill_value=0)
        pr = self.predictions if not run else self.predictions[self.predictions["run"] == run]
        mm = self.model_metrics
        incs = []
        for i in self.ranked_incidents(run)[:6]:
            ex = self.explain(i["incident_id"])
            incs.append({k: i[k] for k in ["incident_id", "run", "start", "services", "priority", "triggers",
                                           "root_cause_service", "root_cause_reason", "instance_ids"]}
                        | {"key_log_lines": [line[:220] for line in ex["evidence"]["log_lines"][:3]],
                           "playbook": [f"{a_['title']}: {a_['action']}" for a_ in ex["recommended_actions"][:2]],
                           "expected_impact": ex["expected_impact"]})
        return {
            "environment": config.CONTEXT,
            "service_health": health.reset_index().to_dict("records"),
            "top_anomalies": [{"id": r.anomaly_id, "run": r.run, "service": r.service, "time": str(r.window_start)[:19],
                               "metric": r.metric, "value": round(r.value, 3), "baseline": round(r.baseline, 3),
                               "score": r.score, "evidence": [e[:220] for e in list(r.evidence)[:2]]}
                              for r in top_a.itertuples()],
            "incidents": incs,
            "risk_table_top": pr.head(6)[["instance_id", "run", "failure_probability", "risk_level", "top_features",
                                          "stall_s", "alert_lead_s"]].round(3).to_dict("records"),
            "forecasts_rising": [f for f in self.forecasts["latest"] if f["status"] in ("rising", "above threshold")
                                 and run in (None, f["run"])],
            "model_quality": {"cv_random_forest": {k: mm["cross_validation"]["random_forest"][k]
                                                   for k in ["precision", "recall", "f1"]},
                              "stall_watchdog": mm["stall_watchdog"]["rule"],
                              "leakage_run_identification_auc": mm["leakage_check"]["run_identification_auc_with_our_features"]},
        }

    def ask(self, question: str, run: str | None = None) -> dict:
        """Answer a question with Gemini (evidence-grounded) or the rule-based fallback."""
        ctx = self.build_context(run)
        if self.api_key:
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=self.api_key)
                resp = client.models.generate_content(
                    model=self.model,
                    contents=f"EVIDENCE (JSON):\n{json.dumps(ctx, default=str)}\n\nQUESTION: {question}",
                    config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2,
                                                       max_output_tokens=1024))
                if resp.text:
                    return {"answer": resp.text.strip(), "source": f"Gemini ({self.model})", "context": ctx}
                reason = "empty response"
            except Exception as e:  # never break the demo
                reason = f"{type(e).__name__}: {str(e)[:120]}"
                log.warning("Gemini call failed (%s) - using rule-based answer", reason)
        else:
            reason = "no GEMINI_API_KEY set"
        return {"answer": self._rule_answer(question, run), "source": f"rule-based fallback ({reason})",
                "context": ctx}

    def _rule_answer(self, q: str, run: str | None) -> str:
        """Keyword-routed answer built from the same evidence (no LLM)."""
        ql = q.lower()
        svc = next((s for s in config.SERVICE_COLORS if s in ql or s.split("-")[1] in ql), None)
        a = self.anomalies[(self.anomalies["classification"] == "real_anomaly")]
        if run:
            a = a[a["run"] == run]
        if svc:
            a = a[a["service"] == svc]
        incs = [i for i in self.ranked_incidents(run) if svc is None or svc in i["services"]]

        if any(w in ql for w in ["latency", "slow", "response time"]):
            lat = a[a["metric"] == "p95_resp_time"].sort_values("score", ascending=False)
            if lat.empty:
                med = self.metrics.groupby("service")["p95_resp_time"].median().dropna()
                return ("No latency anomaly was detected" + (f" on {svc}" if svc else "") + ". Median p95 latency: "
                        + ", ".join(f"{s} {v:.2f}s" for s, v in med.items()) + ".")
            r = lat.iloc[0]
            inc = next((i for i in self.incidents if r["anomaly_id"] in i["anomaly_ids"]), None)
            out = [f"**Latency spike on {r['service']}** at {r['window_start']:%Y-%m-%d %H:%M} ({r['run']}): "
                   f"p95 = **{r['value']:.2f}s** vs baseline {r['baseline']:.2f}s (z = {r['score']}) [{r['anomaly_id']}]."]
            if inc:
                ex = self.explain(inc["incident_id"])
                out.append(f"- Part of **{inc['incident_id']}**; root cause: {inc['root_cause_reason']}")
                out += [f"- `{line[:150]}`" for line in ex["evidence"]["log_lines"][:3]]
                out.append(f"- **What to do:** {ex['recommended_actions'][0]['action']}")
            return "\n".join(out)

        if any(w in ql for w in ["risk", "at risk", "most likely", "fail", "predict"]):
            pr = self.predictions if not run else self.predictions[self.predictions["run"] == run]
            hi = pr[pr["risk_level"].isin(["High", "Medium"])].head(5)
            svc_rank = a.groupby("service").size().sort_values(ascending=False)
            out = ["**Service most at risk:** " + (f"{svc_rank.index[0]} ({svc_rank.iloc[0]} real anomalies)"
                                                    if len(svc_rank) else "none - no real anomalies")]
            out.append("**VMs most likely to fail (early-warning model):**")
            out += [f"- `{p.instance_id[:8]}` ({p.run}) p = **{p.failure_probability:.2f}** ({p.risk_level}) - "
                    f"{p.top_features.split(';')[0]}" for p in hi.itertuples()] or ["- none"]
            return "\n".join(out)

        if not incs:
            return "No incident matches this question" + (f" for {svc}" if svc else "") + "."
        ex = self.explain(incs[0]["incident_id"])
        if any(w in ql for w in ["do", "recommend", "action", "fix", "next"]):
            out = [f"**Top incident {ex['target']}** - {ex['root_cause']['service']} "
                   f"(confidence {ex['confidence']['level']}, {ex['confidence']['source']} {ex['confidence']['value']})."]
            out += [f"{n}. **{a_['title']}** - {a_['action']} *(expected recovery: {a_['expected_recovery']})*"
                    for n, a_ in enumerate(ex["recommended_actions"][:3], 1)]
            return "\n".join(out)
        # default: why / what happened
        out = [ex["summary"], "", "**Evidence:**"]
        out += [f"- {m_}" for m_ in ex["evidence"]["metrics"][:3]]
        out += [f"- `{line[:150]}`" for line in ex["evidence"]["log_lines"][:3]]
        out.append(f"\n**Expected impact:** {ex['expected_impact']}")
        return "\n".join(out)

    # ------------------------------------------------------------ batch report
    def run(self) -> dict:
        """Explain every High-priority incident and every High/Medium-risk VM; save advisor_report.json."""
        report = {"incidents": [self.explain(i["incident_id"]) for i in self.ranked_incidents()
                                if i["priority"] == "High"],
                  "instances": [self.explain(p) for p in self.predictions.loc[
                      self.predictions["risk_level"].isin(["High", "Medium"]), "instance_id"]],
                  "llm": {"enabled": bool(self.api_key), "model": self.model}}
        config.ADVISOR_PATH.write_text(json.dumps(report, indent=1, default=str))
        log.info("explained %d high-priority incidents and %d high/medium-risk VMs; LLM %s",
                 len(report["incidents"]), len(report["instances"]),
                 f"enabled ({self.model})" if self.api_key else "disabled -> rule-based answers")
        return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    adv = AdvisorAgent()
    adv.run()
    for q in ["Why is latency high on nova-api?", "What should I do?", "Which service is most at risk?"]:
        r = adv.ask(q)
        print(f"\nQ: {q}\n[{r['source']}]\n{r['answer']}")
