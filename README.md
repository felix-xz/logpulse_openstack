# LogPulse – Predictive Incident Intelligence

Five collaborating agents analyse historical OpenStack logs to **understand logs → detect anomalies →
correlate events → predict failures → recommend actions**, with a Streamlit dashboard.

Dataset: [Loghub OpenStack](https://zenodo.org/records/8196385) (207,820 lines, 4 labelled failed VMs).
Classical ML only (scikit-learn), runs on a laptop CPU.

## Setup (Windows, Git Bash)
Requires **Python 3.12+** (the pinned numpy 2.5 needs it).
```bash
cd logpulse_openstack
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env          # optional: add GEMINI_API_KEY for LLM answers
```

## Get the data
`pipeline.py` downloads it automatically if `data/raw/` is empty. To do it by hand:
```bash
mkdir -p data/raw
curl -L -o data/raw/OpenStack.tar.gz https://zenodo.org/records/8196385/files/OpenStack.tar.gz
tar -xzf data/raw/OpenStack.tar.gz -C data/raw
```

## Run
```bash
python pipeline.py            # runs Agents 1 -> 5 (~1 min), writes data/processed/ and reports/
streamlit run app.py          # dashboard at http://localhost:8501
```
Single agents: `python -m agents.parser_agent`, `python -m agents.anomaly_agent`, ... (in order).
EDA notebook: `jupyter notebook notebooks/01_eda.ipynb` (already executed, outputs saved).

## Docker
```bash
docker build -t logpulse .
docker run -p 8501:8501 -e GEMINI_API_KEY=your_key logpulse
```
The container runs the pipeline only if its outputs are missing, then starts the dashboard.

## Project structure
```
agents/
  parser_agent.py        Agent 1: regex parsing, templates, labels
  anomaly_agent.py       Agent 2: rolling z-score (1-min metrics) + IsolationForest per VM
  correlation_agent.py   Agent 3: +/-60 s incidents, request/instance links, root cause
  prediction_agent.py    Agent 4: RandomForest early warning, leakage check, stall watchdog, trends
  advisor_agent.py       Agent 5: explain() + ask() (Gemini, rule-based fallback)
config.py                paths, thresholds, windows, risk cut-offs, context
playbook.py              pattern -> action knowledge base
pipeline.py              orchestrator (one command)
app.py                   Streamlit dashboard
notebooks/01_eda.ipynb   EDA with explanations
reports/figures/         charts (EDA + model)          reports/model_metrics.json, anomaly_metrics.json
docs/EXPLANATION.md      plain-English explanation of everything, results, limitations, judge Q&A
docs/DEMO_SCRIPT.md      5-minute presentation script
data/raw/                downloaded logs (git-ignored)   data/processed/  agent outputs
```

## Key results
| | |
|---|---|
| Parsing | 207,820 / 207,820 lines (100 %), 104 templates |
| IsolationForest (held-out abnormal run) | precision 0.67, recall 1.00, F1 0.80 |
| RandomForest early warning (4-fold CV, first 50 % of events) | F1 1.00 (logistic-regression baseline 0.89) |
| Leakage check | run-identification AUC 0.54 with our features |
| Stall watchdog | 4/4 failures, 1 false positive, warns 13–34 s early |

Details and caveats (only 4 labelled failures!) are in [docs/EXPLANATION.md](docs/EXPLANATION.md).

## Screenshots
<!-- Add screenshots after running the app -->
| Overview | Anomalies | Incidents | Predictions | Advisor |
|---|---|---|---|---|
| *(screenshot)* | *(screenshot)* | *(screenshot)* | *(screenshot)* | *(screenshot)* |
