# LogPulse – 5-minute demo script

**Before you start:** `python pipeline.py` has been run, `streamlit run app.py` is open in the browser,
sidebar run = **abnormal**. Optional: `GEMINI_API_KEY` set in `.env` (the demo also works without it).

---

## 0:00 – 0:40 · Problem (no screen, or title slide)
> "Cloud platforms write hundreds of thousands of log lines a day. Failures rarely announce themselves
> with a clear error - by the time someone notices, users are already affected. We built **LogPulse**:
> five collaborating agents that read historical OpenStack logs, find abnormal behaviour, link it across
> services, predict which VMs are going to fail, and recommend what to do."

> "Dataset: Loghub OpenStack - 207,820 lines from a real lab cloud. Faults were injected - machine down,
> network disconnection, disk full - and 4 VMs are labelled as failed."

## 0:40 – 1:20 · Architecture → tab **Agent workflow**
> "Five agents, each a Python class with a `run()` method, passing files to each other:
> **Parser** turns raw text into a table and 104 log templates - 100 % of lines parsed.
> **Anomaly** finds spikes per minute and strange VMs. **Correlation** groups them into incidents and
> names a root-cause service. **Prediction** estimates failure risk early. **Advisor** explains and
> recommends, with Gemini for questions. One command - `python pipeline.py` - runs everything in under a
> minute on a laptop, no GPU."

## 1:20 – 1:50 · The surprising finding → tab **EDA**
Show the boxplot chart (04).
> "First surprise: the abnormal run has **zero ERROR lines** and **no new log messages**. Counting errors
> would find nothing. But look at spawn time: the 4 failed VMs took **29 to 51 seconds**, while normal VMs
> never took more than 22.6. The stall is in one step - *Creating image → VM started*: 13 s normally,
> up to 44 s for the failures. Timing is the signal."

## 1:50 – 2:40 · Detect → tab **Anomalies**
Metric = `max_spawn_time`, service = nova-compute, run = abnormal.
> "The statistical agent compares every minute with the previous 30. Here: spawn time **41.8 s vs a
> baseline of 19.9 - z-score 22**, and 50.7 s at 21:43. A spike in volume alone would be marked a
> *normal spike*; spikes in errors, latency or spawn time are *real anomalies*."

Scroll to the IsolationForest chart.
> "The ML agent learned what a normal VM looks like from the normal runs only - no labels. On the
> abnormal run it finds **all 4 failed VMs** - recall 1.0, precision 0.67. The 4 red dots are the labelled
> failures." Open the expander **A0001** (VM 544fd51c): "every finding comes with the raw log lines -
> here, 35 seconds of silence between *Creating image* and *VM Started*."

## 2:40 – 3:10 · Correlate → tab **Incidents & Correlation**
Select **INC-001** (default).
> "The correlation agent groups anomalies within 60 seconds and follows request ids from nova-api to
> nova-compute. INC-001 contains two failed VMs and the spawn-time spike; root-cause candidate:
> **nova-compute**." Point to the evidence graph and timeline.
Switch run to **normal2**, select **INC-030**.
> "A multi-service example from the 'normal' run: API latency jumps to 2.2 s, keystone returns 503, then
> API traffic drops to zero - an outage. Root cause: **nova-api**, because it went wrong first."

## 3:10 – 3:50 · Predict → tab **Predictions & Risk** (run = abnormal)
> "The prediction agent only sees the **first half** of each VM's events. The 4 failed VMs get
> **High risk, 0.91–0.96**; one borderline slow VM is Medium. Cross-validated F1 is 1.0, logistic
> regression 0.89."
> "With only 4 failures, we were suspicious of that number - so we did a **leakage check**: a model
> trying to guess *which log file* a VM came from scores AUC 0.54, a coin flip. If we had used timestamps
> it would be 1.0 - so we excluded them."
> "And the real-time **stall watchdog**, learned from normal runs, fires **13 to 34 seconds before** the
> slow spawn finishes - 4 of 4 caught, zero alerts on the normal runs."

## 3:50 – 4:30 · Explain & recommend → tab **Ask the Advisor**
Select INC-001 → **Explain this**.
> "The advisor gives root cause, evidence, confidence and playbook actions: inspect the hypervisor, disk
> I/O and host reachability, migrate or rebuild the VM, expected recovery 2–10 minutes."
Switch the sidebar to **All runs**, click **"Why is latency high on nova-api?"**
> (In the abnormal run alone the honest answer is "no latency anomaly" - latency was normal there.)
> "Questions are answered by Gemini - but only from a JSON evidence pack, citing log lines. Without an
> API key it falls back to rules, so the demo never breaks."

## 4:30 – 5:00 · Results, limitations, next steps
> "Results: 100 % parsing; all 4 failures detected, correlated, predicted and explained; real outages
> found even in the 'normal' runs. Honest limits: only 4 labels, so metrics are uncertain; no CPU/memory
> metrics in this dataset; trends gave no warning because these failures were sudden. Next: streaming
> input, per-host baselines, more failure types and operator feedback. Thank you!"

---
**Backup answers:** see "Questions judges may ask" in `docs/EXPLANATION.md`.
