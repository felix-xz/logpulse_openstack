"""Central configuration for LogPulse: paths, thresholds, window sizes, risk cut-offs.

Every "magic number" used by the agents lives here so it can be tuned in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# raw log file -> run name
LOG_FILES = {
    "normal1": DATA_RAW / "openstack_normal1.log",
    "normal2": DATA_RAW / "openstack_normal2.log",
    "abnormal": DATA_RAW / "openstack_abnormal.log",
}
LABEL_FILE = DATA_RAW / "anomaly_labels.txt"
DATASET_URL = "https://zenodo.org/records/8196385/files/OpenStack.tar.gz"
NORMAL_RUNS = ["normal1", "normal2"]

# processed outputs (the "message bus" between agents)
PARSED_PATH = DATA_PROCESSED / "parsed.parquet"
TEMPLATES_PATH = DATA_PROCESSED / "templates.csv"
PARSER_STATS_PATH = DATA_PROCESSED / "parser_stats.json"
METRICS_PATH = DATA_PROCESSED / "metrics.parquet"
ANOMALIES_PARQUET = DATA_PROCESSED / "anomalies.parquet"
ANOMALIES_JSON = DATA_PROCESSED / "anomalies.json"
INSTANCE_SCORES_PATH = DATA_PROCESSED / "instance_scores.parquet"
INCIDENTS_PATH = DATA_PROCESSED / "incidents.json"
PREDICTIONS_PATH = DATA_PROCESSED / "predictions.parquet"
FORECASTS_PATH = DATA_PROCESSED / "forecasts.json"
ADVISOR_PATH = DATA_PROCESSED / "advisor_report.json"
MODEL_METRICS_PATH = REPORTS / "model_metrics.json"
ANOMALY_METRICS_PATH = REPORTS / "anomaly_metrics.json"
IFOREST_MODEL_PATH = MODELS / "isolation_forest.joblib"
RF_MODEL_PATH = MODELS / "random_forest.joblib"

# ---------------------------------------------------------------- Agent 2: anomaly detection
WINDOW = "1min"            # size of the time windows for baseline metrics
ROLLING_WINDOW = 30        # number of past windows used for the rolling z-score baseline
MIN_PERIODS = 10           # need at least this many past windows before scoring
Z_THRESHOLD = 3.0          # |z| above this = statistical anomaly
MIN_ABS_ERRORS = 1         # an error-count spike must contain at least this many errors
METRICS_TO_SCORE = ["log_volume", "error_count", "warning_count", "error_rate",
                    "p95_resp_time", "non_2xx_count", "max_spawn_time"]
# Metrics whose spike means "something is wrong" (vs. volume, which can be a harmless burst)
SEVERE_METRICS = {"error_count", "error_rate", "p95_resp_time", "non_2xx_count", "max_spawn_time",
                  "log_volume_drop"}
DROP_RATIO = 0.5           # volume below 50 % of its baseline (and z < -3) = traffic drop
EVIDENCE_LINES = 5         # raw log lines attached to every anomaly
IFOREST_N_ESTIMATORS = 200
IFOREST_THRESHOLD_PCT = 99  # flag instances scoring above the 99th pct of normal-run training scores
RANDOM_STATE = 42

# ---------------------------------------------------------------- Agent 3: correlation
CORRELATION_WINDOW_S = 60  # anomalies within +/- 60 s are grouped into one incident
CONTEXT = {
    "environment": "lab-openstack",
    "version": "OpenStack Nova (Mitaka-era lab, logs from May 2017)",
    "dependencies": {          # caller -> callee
        "nova-api": ["nova-scheduler"],
        "nova-scheduler": ["nova-compute"],
        "nova-compute": [],
    },
    "service_order": ["nova-api", "nova-scheduler", "nova-compute"],
}

# ---------------------------------------------------------------- Agent 4: prediction
PREFIX_RATIO = 0.5         # use only the first 50 % of an instance's events (early warning)
PREFIX_SENSITIVITY = [0.25, 0.4, 0.5, 0.75, 1.0]   # also report how early we can predict
STALL_MARGIN_S = 1.0       # watchdog threshold = slowest normal "Creating image -> VM started" + margin
TEST_SIZE = 0.3
CV_FOLDS = 5               # reduced automatically if there are fewer positive examples
RISK_HIGH = 0.7
RISK_MEDIUM = 0.4
TREND_LAST_N = 15          # fit the linear trend on the last N windows
TREND_THRESHOLDS = {       # thresholds used for "time to threshold"
    "error_rate": 0.05,
    "p95_resp_time": 1.0,  # seconds
    "max_spawn_time": 30.0,  # seconds
}

# ---------------------------------------------------------------- Agent 5: advisor
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash"   # override with GEMINI_MODEL in .env

# ---------------------------------------------------------------- chart colours (validated palette)
SERVICE_COLORS = {"nova-api": "#257de0", "nova-compute": "#f47230", "nova-scheduler": "#00b894"}
STATUS_COLORS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#0aac23"}
NORMAL_COLOR, FAILED_COLOR = "#257de0", "#dc3c3d"
