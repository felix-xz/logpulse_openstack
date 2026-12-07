# LogPulse – Plain-English Explanation

LogPulse is a system of **5 collaborating agents** that reads historical OpenStack logs and answers:
*What looks abnormal? Which events belong together? Which VM is likely to fail? What should we do?*

```
raw logs → [1 Parser] → [2 Anomaly] → [3 Correlation] → [4 Prediction] → [5 Advisor] → dashboard / Q&A
```

All numbers in this document come from real runs of the code on the Loghub OpenStack dataset.

**Why classical ML?** We deliberately use simple, explainable techniques (z-scores, IsolationForest,
RandomForest, logistic regression, linear trends). Landauer et al., *"A Critical Review of Common Log
Data Sets Used for Evaluation of Sequence-based Anomaly Detection Techniques"* (FSE 2024) showed that on
these public log datasets, simple techniques already detect most anomalies, and that deep-learning
results are often inflated by dataset artefacts. Our own EDA confirms this: on OpenStack the failures
are found with one timing feature. Classical models also run on a laptop CPU in seconds and every
prediction can be explained.

---

## Day 1 – Milestone 1: Setup & exploration

### The dataset
Loghub OpenStack (Zenodo record 8196385), from a CloudLab OpenStack (Nova) deployment where VMs were
created and deleted in a loop.

| file | lines | time range | VMs |
|---|---|---|---|
| `openstack_abnormal.log` | 18,434 | 14 May 2017 19:39 – 21:56 (2.3 h) | 198 |
| `openstack_normal1.log` | 52,312 | 16 May 00:00 – 06:25 (6.4 h) | 557 |
| `openstack_normal2.log` | 137,074 | 16 May 15:15 – 17 May 12:02 (20.8 h) | 1,315 |
| `anomaly_labels.txt` | 4 VM ids | – | 4 labelled as failed |

**Total: 207,820 lines.** Failures (machine down, network disconnection, disk full) were injected
into the abnormal run; **only 4 VMs are labelled** as anomalous. That small number shapes every
modelling decision below.

### Agent 1 – ParserAgent (`agents/parser_agent.py`)
* **Input:** the three raw `.log` files + `anomaly_labels.txt`.
* **Logic:** we first printed the head of every file and designed the regex from the real format:
  ```
  <source_file> <date> <time> <pid> <LEVEL> <component> [<req-id> <user> <tenant> - - -] <message>
  ```
  The `[...]` block can be `[-]` or missing (multi-line Python tracebacks), so it is optional.
  From the message we extract `instance_id` (`[instance: <uuid>]`; for API lines also `/servers/<uuid>`
  and `for instance <uuid>`, so API calls can be linked to a VM), and the HTTP fields
  (`method`, `url_path`, `status`, `resp_time`).
  **Templates:** variable parts (request ids, UUIDs, IPs, long hex ids, URL-encoded timestamps,
  numbers) are replaced by `<*>`, so `Took 41.81 seconds to spawn` and `Took 19.70 seconds to spawn`
  become the same template. Templates are numbered by frequency (`T001` = most common).
  **Label:** `label = 1` if the line's instance_id is in `anomaly_labels.txt`.
* **Output:** `data/processed/parsed.parquet` (one row per line), `templates.csv`, `parser_stats.json`.
* **Result:** **207,820 / 207,820 lines parsed (100 %, 0 unparsed)**, **104 templates**, 2,069 VMs.

### Key EDA findings (`notebooks/01_eda.ipynb`, charts in `reports/figures/`)
1. **The data is clean and repetitive:** the top template (`GET /servers/detail` polling) is 32 % of
   all lines.
2. **The injected failures are silent.** The abnormal run has **0 ERROR lines**, there is **no template
   that exists only in the abnormal run**, and the 4 failed VMs use the same 28-event sequence as
   healthy VMs. An "error counter" or "new message" detector would find nothing.
3. **Timing is the signal.** The 4 labelled VMs are exactly the **4 slowest spawns** of the abnormal
   run (29.5 / 31.3 / 41.8 / 50.7 s, vs a normal maximum of 22.6 s in both normal runs). The stall is in
   one step: **"Creating image → VM started" takes 22–44 s instead of ~13 s**.
4. **The signal comes early:** that step is in the first half of the VM lifecycle, before the spawn is
   finished - so it can be used for *early warning*.
5. **The "normal" runs contain real, unlabelled problems:** 8 image-cache tracebacks
   (`InvalidDiskInfo: qemu-img ... No such file`, a disk problem) and a **keystone 503 auth failure at
   06:25 on 17 May** with API latency up to **4.16 s** - immediately after which API traffic stops and
   no VM is created for ~5.5 hours. A real "latency spike before outage".
6. **Volume spikes are harmless here** (polling, periodic jobs), so volume must be combined with error /
   latency signals.
7. **No gradually rising resource metric exists.** Resource claims are constant; the resource tracker
   only toggles between "0 VMs" (512 MB used) and "1 VM" (2,560 MB). We say this honestly and use
   **spawn time** as the "load" proxy.
8. **Cross-service flow:** the same `request_id` appears in nova-api (`POST /servers`) and nova-compute
   (claim, create image, spawn) - this is how requests are followed. nova-scheduler lines never carry an
   instance id (0 of 866).

---

## Day 1 – Milestone 2: Anomaly detection

### Agent 2 – AnomalyAgent (`agents/anomaly_agent.py`)
Two complementary detectors, because different problems look different.

**A. Statistical detector (time windows)**
* **Input:** `parsed.parquet`.
* **Logic:**
  1. For every run × service × **1-minute window** compute: log volume, error count, warning count,
     error rate, p95 response time, non-2xx count, and **max spawn time** (extracted from
     "Took X seconds to spawn" lines - added after the EDA showed timing is the signal).
     Saved as `metrics.parquet` (5,302 windows).
  2. **Rolling z-score:** compare each window with the mean and standard deviation of the previous
     **30 windows** (configurable in `config.py`). Flag **z > 3**. (A minimum standard deviation per
     metric stops a flat baseline from giving infinite z-scores.)
  3. **Normal spike vs real anomaly rule:**
     * spike in errors, error rate, p95 latency, non-2xx or spawn time → **real anomaly**
     * sudden **traffic drop** (volume < 50 % of baseline and z < −3) → **real anomaly** (possible outage)
     * spike only in volume / warnings, with errors and latency unchanged → **normal spike**
* **Result:** 23 windows flagged: **15 real anomalies, 8 normal spikes**.
  * abnormal run: 2 real anomalies - nova-compute max spawn time **41.8 s vs baseline 19.9 s (z = 21.9)**
    at 21:08 and **50.7 s vs 19.9 s (z = 30.8)** at 21:43. Both are labelled failed VMs.
  * normal runs: 8 image-cache error bursts (disk problem), keystone 503 errors, the 06:25 latency
    spike (p95 **2.24 s vs 0.37 s, z = 18.7**) followed by three **traffic-drop** windows
    (API volume 0 vs baseline ~70/min) - the outage.
  * all 8 normal spikes are nova-api volume bursts (87–94 lines/min vs ~71) with no error or latency
    change.

**B. ML detector (per VM) – IsolationForest**
* **Features per VM:** count of each template (104 columns) + sequence length, duration, longest gap
  between events, mean gap, error count, warning count, max response time, number of API calls.
  No time-of-day, run name, request id or pid is used (those would identify the run, not the problem).
* **Data hygiene:** 13 VMs whose lifecycle is cut by the start/end of a log file are excluded (decided by
  time only, not by content).
* **Training:** IsolationForest (200 trees) trained **only on the normal runs** (unsupervised; the
  labels are never used for training). Threshold = 99th percentile of the normal-run scores.
* **Evaluation on the held-out abnormal run (193 VMs, 4 labelled failures):**

  | | predicted normal | predicted anomaly |
  |---|---|---|
  | **actual normal** | 187 | 2 |
  | **actual failure** | 0 | **4** |

  **Precision 0.67, Recall 1.00, F1 0.80.** The labelled failures rank **1, 3, 4, 5** out of 193.
  The 2 false positives: `d7d68893` (spawn 26.7 s - the 5th slowest VM, arguably also degraded) and
  `657e9e59` (slightly long gaps).
  On *all* 2,056 VMs (training runs included) the detector flags 25 (P 0.16, R 1.00) - the extra 19
  are, by construction, the 1 % most unusual VMs of the normal runs.
* Saved model: `models/isolation_forest.joblib`.

**Evidence:** every anomaly record (`anomalies.parquet` / `.json`, 48 records) contains service, time
window, triggering metric/feature, value vs baseline, z-score or model score, and 3–5 raw log lines
chosen to explain it (e.g. the slow "Took X seconds to spawn" lines, the slowest HTTP calls, the error
lines, or the lines around a VM's longest silence).

### Day 1 dashboard
`streamlit run app.py` → **Overview** (KPIs, service health table with risk colour, volume per minute)
and **Anomalies** (filterable table, metric chart with rolling baseline and anomaly markers,
IsolationForest score chart, evidence expanders) plus the **EDA** chart gallery.

---

## Day 2 – Milestone 3: Correlate, predict, recommend

### Agent 3 – CorrelationAgent (`agents/correlation_agent.py`)
* **Input:** `anomalies.parquet` (only the 40 *real* anomalies; normal spikes are ignored) + `parsed.parquet`.
* **Logic:**
  1. **Time grouping:** anomalies of the same run whose time ranges are within **±60 s**
     (`CORRELATION_WINDOW_S`) are merged into one incident. A VM anomaly is timed by its *longest
     silence* (when it got stuck), not by when the VM was created.
  2. **Event linking:** the incident timeline contains the lines of the anomalous VMs, every line that
     shares a **request_id** with them (this is how `POST /servers` in nova-api is linked to the claim and
     spawn in nova-compute), and ERROR/CRITICAL lines in the time span. Request ids that touch many VMs
     (periodic tasks) are ignored - they would link everything to everything.
  3. **Root-cause candidate** = the service with the **earliest anomaly**. Service-level (window)
     anomalies are preferred over VM-level ones, because a slow VM is usually a *symptom*. Every
     incident gets a one-line justification.
  4. **Context** from `config.py`: environment `lab-openstack`, version, dependencies
     api → scheduler → compute (used to list impacted callers).
  5. **Priority:** High if the incident has ≥2 anomalies, several services, or a z-score ≥10.
* **Output:** `incidents.json` - **30 incidents (12 High, 18 Medium)**.
* **Validation against the labels:** all 4 failed VMs end up in **2 High incidents** of the abnormal run:
  * **INC-001** (21:07–21:09): VMs `544fd51c` + `ae651dff` + the spawn-time window anomaly (41.8 s, z 21.9).
  * **INC-003** (21:42–21:47): VMs `a445709b` + `1643649d` + `d7d68893` (unlabelled, 26.7 s spawn) + the
    spawn-time window anomaly (50.7 s, z 30.8).
  Root cause for both: nova-compute (only service affected) - correct, the faults were injected on the
  compute host.
* **Multi-service example (root cause in one service):** **INC-030** (normal2, 17 May 06:25). nova-api
  p95 latency 2.24 s (z 18.7) at 06:25 → keystone `503` "Unable to validate token" → API traffic drops
  to 0 (3 drop windows flagged; it stays near 0 for hours) → a VM on nova-compute is left half-finished
  (20 of the usual 28 events, never deleted; VM-level symptom).
  Root cause: **nova-api** ("first service-level anomaly at 06:25:00; nova-compute only has VM-level
  symptoms").

### Agent 4 – PredictionAgent (`agents/prediction_agent.py`)
**A. Early-warning model per VM**
* **Features** from **only the first 50 %** of each VM's events (`PREFIX_RATIO`) - 26 features (template
  counts + timing). 2,056 VMs (13 truncated ones excluded), **4 failures**.
* **Models:** `RandomForestClassifier(class_weight="balanced")` vs a **logistic-regression baseline**.
* **Evaluation:**

  | | hold-out test (30 %, stratified) | 4-fold stratified CV (out-of-fold) |
  |---|---|---|
  | RandomForest | P 1.00 / R 1.00 / **F1 1.00** (617 VMs, **1** failure) | P 1.00 / R 1.00 / **F1 1.00**, ROC-AUC 1.00 |
  | Logistic regression | P 1.00 / R 1.00 / F1 1.00 | P 0.80 / R 1.00 / **F1 0.89** (1 false positive) |

  * "5-fold" CV was reduced to **4 folds** because there are only 4 failures - otherwise one fold would
    contain no failure and its F1 would be meaningless. Fold F1s: RF [1, 1, 1, 1]; LR [1, 1, 1, 0.67].
  * **Be careful with these perfect numbers:** 4 positives and one very strong timing signal make the
    problem easy; the hold-out set contains a single failure. They show the signal is real, not that the
    model would be perfect elsewhere.
* **Feature importance:** max_gap_s 0.32, mean_gap_s 0.30, duration_s 0.28, max_resp_time 0.05 - the
  model uses *timing*, exactly what the EDA found.
* **How early?** CV F1 with different prefixes: 25 % of events (7/28: only the claim lines) → **F1 0.00**;
  40 % (12/28) → 1.00; 50 % → 1.00. The signal appears once "VM started" arrives late.
* **Honest lead-time check:** the 50 % prefix ends at the "network-vif plugged" event, which is ~0.02 s
  before "spawn finished" - so this model warns ~**22.5 s before the VM lifecycle ends**, but not before
  the slow spawn finishes. That is why we added B.

**B. Real-time stall watchdog (true early warning)**
* Rule learned from the normal runs only: in 1,868 normal VMs "Creating image → VM started" takes
  median 13.1 s, max 15.3 s. **Alert if "VM Started" has not appeared 16.3 s after "Creating image"**.
* Abnormal run: **4/4 failures caught, 1 false positive** (`d7d68893`, the borderline 26.7 s spawn),
  **0 alerts in the normal runs**. Warning lead time: **13.2, 15.0, 25.5, 34.4 s before the slow spawn
  finished** - the alert fires *while* the VM is stuck.

**C. Risk table** (`predictions.parquet`): out-of-fold failure probability per VM (each VM is scored by a
model that never saw it), risk level (**High ≥ 0.7, Medium 0.4–0.7, Low < 0.4**), and top contributing
features (feature importance × how far the VM's value is from the normal median, e.g.
`max_gap_s=34.6 (normal 13.1)`). Result: **4 High** (exactly the 4 labelled failures, p = 0.91–0.96),
**1 Medium** (`d7d68893`, p = 0.42), 2,051 Low.

**D. Trend forecasting** (`forecasts.json`): a straight line is fitted to the last 15 one-minute windows
of error rate, p95 latency and max spawn time per service; if it rises, "time to threshold" =
(threshold − current) / slope (thresholds: error rate 5 %, p95 1.0 s, spawn 30 s).
* Example: at the end of normal2, nova-api p95 latency is rising (0.96 s, +0.08 s/min) → threshold
  1.0 s in **0.4 min**.
* **Back-test (honest):** in the 15 minutes *before* each High incident, the trend was flat (time to
  threshold of hundreds of minutes or none). These failures were **sudden**, so trend extrapolation gives
  no useful warning on this dataset; the VM-level model and the watchdog do.

**Data-leakage check (important):** normal and abnormal logs come from **different runs on different
days**, so a model could learn "which file is this?" instead of "is this VM failing?".
1. We never use timestamps, time of day, run name, file name, request ids, instance ids, pids, line
   numbers or HTTP response length as features.
2. **Run-identification test:** a RandomForest trying to predict *which run a VM came from* using our
   features reaches only **ROC-AUC 0.54** (≈ coin flip) → our features carry no run fingerprint.
   With start-time features added it reaches **AUC 1.00** - and those time features would rank 4th and
   5th in importance for the failure model (all 4 failures happened within 40 minutes of one evening).
   So they are excluded.
3. **Within-run test:** training and testing only inside the abnormal run (same day, same conditions for
   both classes) still gives **F1 0.89, ROC-AUC 0.997** (1 false positive: `d7d68893`).
Conclusion: the model learns VM *behaviour* (slow start), not run artefacts.

Outputs: `predictions.parquet`, `forecasts.json`, `reports/model_metrics.json`,
`reports/figures/06_confusion_matrix.png`, `07_feature_importance.png`, `models/random_forest.joblib`.

### Recommendations – `playbook.py`
A small knowledge base: pattern → **action, explanation, confidence source, expected recovery time**.
Entries: API latency spike, scheduler "no valid host"/spawn failure, network/connectivity (incl. keystone
503), disk/resource (InvalidDiskInfo, qemu-img), rising error trend, instance lifecycle failure / slow
build, traffic drop / outage, and normal spike (no action).
`match_playbook()` scores entries: +2 if the triggering metric matches, +2 if a keyword appears in the
evidence lines, +1 if the service matches; the generic "rising error trend" is only used if nothing more
specific matches. Confidence = model probability (VM-level root cause) or detector z-score
(service-level root cause).

---

## Day 2 – Milestone 4: Advisor + end-to-end demo

### Agent 5 – AdvisorAgent (`agents/advisor_agent.py`)
* **`explain(incident_or_vm)`** (no LLM needed): returns root cause + reason, evidence (key log lines,
  metric value vs baseline, prediction), playbook actions with expected recovery, confidence (level,
  value, source) and expected impact. Example for INC-001: *"nova-compute ... max spawn time 41.81 vs
  baseline 19.90 (z 21.9) ... VM 544fd51c failure probability 0.91 ... Recommended: Instance lifecycle
  failure / slow build → inspect hypervisor, image backend / disk I/O ..."*, confidence High (0.956).
* **`ask(question)`**: builds a compact JSON evidence pack (~18 KB: service health, top anomalies with
  log lines, top incidents with root cause + playbook, risk table, rising forecasts, model quality) and
  sends it to **Gemini** via `google-genai` (`GEMINI_API_KEY`, `GEMINI_MODEL`, default
  `gemini-3.5-flash`). System prompt: *answer ONLY from the evidence, cite ids / metrics / log lines,
  be concise*.
* **Fallback:** if there is no key or the call fails, a rule-based answer is built from the same
  evidence (questions about latency, risk, actions, causes are routed by keywords). The UI shows which
  source answered. Tested: the fallback triggers on a simulated network error; the Gemini path was
  tested with a mocked client (no real API key was available while building).

### `pipeline.py`
`python pipeline.py` runs Agents 1→5 with timed console logs (~55 s on a laptop CPU) and downloads the
dataset automatically if `data/raw/` is empty.

### Dashboard (`app.py`)
Tabs: **Overview** · **EDA** · **Anomalies** · **Incidents & Correlation** (incident list, evidence graph,
timeline) · **Predictions & Risk** (risk table, RF vs LR metrics, confusion matrix, feature importance,
leakage check, "how early" chart, watchdog, time-to-threshold forecast) · **Ask the Advisor** (chat +
"Explain this" button) · **Agent workflow** (diagram + table). A sidebar selects the run.

---

## Results summary

| what | result |
|---|---|
| Parsing | 207,820 / 207,820 lines (100 %), 104 templates, 2,069 VMs |
| Statistical detector | 5,302 windows → 15 real anomalies + 8 normal spikes |
| IsolationForest (held-out abnormal run) | P 0.67, R 1.00, F1 0.80 (failures ranked 1, 3, 4, 5 / 193) |
| Correlation | 30 incidents (12 High); all 4 failures in 2 High incidents; multi-service INC-030 root cause nova-api |
| RandomForest early warning (4-fold CV) | P 1.00, R 1.00, F1 1.00, AUC 1.00 (LR baseline F1 0.89) |
| Leakage check | run-identification AUC 0.54 (no run fingerprint); within-abnormal-run F1 0.89 |
| Stall watchdog | 4/4 caught, 1 FP, 0 alerts in normal runs, lead 13–34 s |
| Trend back-test | no rising trend before incidents (sudden failures) |

## Limitations
* **Only 4 labelled failures.** All model metrics have huge uncertainty; perfect CV scores are not proof
  of perfect real-world performance.
* **Labels cover only the injected VM faults.** The detected image-cache errors and the keystone outage in
  the "normal" runs are real problems but cannot be scored against labels.
* **We cannot tell which fault type** (machine down / network / disk) hit which VM - the labels don't say,
  and the logs show the same symptom (slow VM start). The playbook therefore recommends checking the host
  side (hypervisor, disk I/O, reachability).
* **No real resource metrics** (CPU %, memory %, disk %) exist in this dataset; spawn time is the proxy.
* **One compute host, one VM at a time** (lab workload) - very regular, which makes timing anomalies easy
  to spot. A busy production cloud would need per-host baselines.
* **Batch, not streaming:** we analyse historical files (streaming was out of scope). The stall watchdog
  shows how the same logic would run live.
* **Thresholds** (z > 3, 30-window baseline, ±60 s, risk cut-offs) are sensible defaults, not tuned.
* **Rolling baseline contamination:** after one big spike the rolling std grows, so a second spike a few
  minutes later can be missed (the 21:09 and 21:47 slow spawns were caught by IsolationForest, not by the
  window detector).

## Questions judges may ask
**Why not deep learning (LSTM / DeepLog / transformers)?** No GPU, a 2-day budget, and - more
importantly - the critical review by Landauer et al. (FSE 2024) shows simple methods already detect most
anomalies in these datasets. Here one timing feature separates the failures; a deep model would add cost
and remove explainability.

**Isn't F1 = 1.0 suspicious?** Yes, so we checked: (1) only 4 positives, so we report it with that
caveat; (2) the run-identification AUC of 0.54 shows features don't encode the run; (3) inside the
abnormal run alone we still get F1 0.89; (4) we excluded time features that *would* leak (AUC 1.0).

**How is this "prediction" and not just detection?** The RF only sees the first half of each VM's
events, before the "spawn finished" outcome is logged; the stall watchdog alerts 13–34 s before the slow
spawn completes. We also show honestly that the 50 % model's lead is small and that trends gave no lead.

**How do you separate a normal spike from a real anomaly?** Volume-only spikes (more polling, batch of VM
creations) are "normal spikes"; spikes in errors, latency, non-2xx, spawn time, or a sudden traffic drop
are "real anomalies". 8 normal spikes were found - all API volume bursts with flat latency/errors.

**How do you find the root cause across services?** Group anomalies within ±60 s, follow request ids
from nova-api to nova-compute, then pick the earliest service-level anomaly (INC-030: nova-api latency
and keystone 503 came before the compute-side symptom).

**What if the LLM hallucinates?** It only receives a small JSON evidence pack and is told to answer only
from it and cite ids; `explain()` and the fallback are fully deterministic, so the demo never depends
on the LLM.

**Why are there anomalies in the normal runs?** "Normal" only means no faults were injected. The logs
still contain real problems (image-cache InvalidDiskInfo tracebacks, a keystone outage at 06:25). Finding
them is a feature, not a false alarm.

**What would you do next?** Stream logs (e.g. tail + the same agents), per-host baselines, label more
failure types, add real resource metrics, robust (median/MAD) baselines, and feedback buttons so operators
can confirm or reject alerts.
