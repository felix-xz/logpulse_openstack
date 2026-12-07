"""LogPulse orchestrator: runs Agents 1 -> 5 in order and saves every output to data/processed/.

Usage:  python pipeline.py
"""
from __future__ import annotations

import logging
import sys
import tarfile
import time
import urllib.request

import config
from agents.advisor_agent import AdvisorAgent
from agents.anomaly_agent import AnomalyAgent
from agents.correlation_agent import CorrelationAgent
from agents.parser_agent import ParserAgent
from agents.prediction_agent import PredictionAgent

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s", stream=sys.stdout)
log = logging.getLogger("Pipeline")


def step(name: str):
    """Small timer that prints how long each agent took."""
    class _T:
        def __enter__(self):
            log.info("---- %s ----", name)
            self.t = time.perf_counter()

        def __exit__(self, *exc):
            log.info("%s finished in %.1fs", name, time.perf_counter() - self.t)
    return _T()


def download_dataset() -> None:
    """Download and extract Loghub OpenStack into data/raw/ (used when the raw files are missing)."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    archive = config.DATA_RAW / "OpenStack.tar.gz"
    log.info("downloading %s ...", config.DATASET_URL)
    urllib.request.urlretrieve(config.DATASET_URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(config.DATA_RAW, filter="data")   # 'data' filter blocks unsafe paths
    log.info("extracted to %s", config.DATA_RAW)


def main() -> None:
    """Run the five agents end-to-end."""
    needed = list(config.LOG_FILES.values()) + [config.LABEL_FILE]
    if any(not p.exists() for p in needed):
        download_dataset()
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        sys.exit(f"Missing raw files in {config.DATA_RAW}: {missing}. Download them manually (see README.md).")
    for d in (config.DATA_PROCESSED, config.REPORTS, config.FIGURES, config.MODELS):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with step("Agent 1 ParserAgent"):
        parser = ParserAgent()
        parsed, templates = parser.run()
        log.info("[ParserAgent] parsed %s lines (%.2f%%), %d templates",
                 f"{parser.stats['parsed_lines']:,}", 100 * parser.stats["parse_rate"], len(templates))

    with step("Agent 2 AnomalyAgent"):
        anomaly = AnomalyAgent()
        metrics, anomalies, _ = anomaly.run(parsed)

    with step("Agent 3 CorrelationAgent"):
        incidents = CorrelationAgent().run(parsed, anomalies)

    with step("Agent 4 PredictionAgent"):
        predictions, report = PredictionAgent().run(parsed, metrics, incidents)

    with step("Agent 5 AdvisorAgent"):
        advisor = AdvisorAgent()
        advisor.run()

    cv = report["cross_validation"]["random_forest"]
    ad = anomaly.eval_metrics["abnormal_run_heldout"]
    log.info("==== DONE in %.1fs ====", time.perf_counter() - t0)
    log.info("lines %s | anomalies %d (%d real) | incidents %d | high-risk VMs %d",
             f"{len(parsed):,}", len(anomalies), int((anomalies["classification"] == "real_anomaly").sum()),
             len(incidents), int((predictions["risk_level"] == "High").sum()))
    log.info("IsolationForest (held-out abnormal run): P=%.2f R=%.2f F1=%.2f", ad["precision"], ad["recall"], ad["f1"])
    log.info("RandomForest early warning (%d-fold CV): P=%.2f R=%.2f F1=%.2f",
             report["cross_validation"]["k_folds"], cv["precision"], cv["recall"], cv["f1"])
    log.info("Outputs in %s - start the dashboard with: streamlit run app.py", config.DATA_PROCESSED)


if __name__ == "__main__":
    main()
