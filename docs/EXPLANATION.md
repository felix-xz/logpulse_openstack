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
