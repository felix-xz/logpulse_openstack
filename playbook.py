"""Knowledge base: detected pattern -> recommended action.

Each entry says how to recognise the pattern (template keywords, anomaly metric, service),
what to do, why, where the confidence number comes from, and the expected recovery time.
"""
from __future__ import annotations

PLAYBOOK: dict[str, dict] = {
    "api_latency_spike": {
        "title": "API latency spike",
        "keywords": [],
        "metrics": ["p95_resp_time"],
        "services": ["nova-api"],
        "action": "Check nova-api worker saturation and the slowest endpoints (e.g. GET /servers/detail); "
                  "scale API workers or rate-limit polling clients; verify DB / keystone latency.",
        "explanation": "p95 response time rose far above its rolling 30-minute baseline. Latency spikes on "
                       "the API usually precede client time-outs and failed requests.",
        "confidence_source": "z-score of p95_resp_time (statistical detector)",
        "expected_recovery": "5-15 min after scaling / throttling",
    },
    "scheduler_spawn_failure": {
        "title": "Scheduler 'No valid host' / spawn failure",
        "keywords": ["no valid host", "novalidhost", "failed to spawn", "build of instance", "aborted",
                     "exceeded max scheduling attempts"],
        "metrics": [],
        "services": ["nova-scheduler"],
        "action": "Check compute-node capacity (RAM/disk/vCPU) and nova-compute service status "
                  "(`openstack compute service list`); re-enable or add hosts; retry the build.",
        "explanation": "The scheduler could not place the VM or the build was aborted - usually because "
                       "hosts are full, disabled or unreachable.",
        "confidence_source": "keyword match in log template + detector score",
        "expected_recovery": "10-30 min (capacity fix) ",
    },
    "network_connectivity": {
        "title": "Network / connectivity errors",
        "keywords": ["connection refused", "timed out", "unreachable", "bad response code",
                     "status: 503", "unable to validate token", "failed to fetch token"],
        "metrics": ["non_2xx_count"],
        "services": [],
        "action": "Check neutron agents / OVS on the compute node, keystone reachability and the "
                  "management network; restart the affected agent if it is down.",
        "explanation": "Services failed to talk to each other (e.g. keystone token validation returned 503). "
                       "Network disconnection was one of the injected fault types in this lab.",
        "confidence_source": "keyword match + detector score",
        "expected_recovery": "5-20 min after the link / agent is restored",
    },
    "disk_resource": {
        "title": "Disk / resource problem",
        "keywords": ["invaliddiskinfo", "no such file", "qemu-img", "insufficient", "no space",
                     "disk full", "diskfull"],
        "metrics": [],
        "services": ["nova-compute"],
        "action": "Check free disk on /var/lib/nova/instances and _base image cache; clean orphaned "
                  "base images; check RAM/disk claims against limits.",
        "explanation": "The compute node reported disk-image or resource errors. Disk-full was one of the "
                       "injected faults; image-cache errors are an early sign.",
        "confidence_source": "keyword match + detector score",
        "expected_recovery": "15-30 min (cleanup / add storage)",
    },
    "rising_error_trend": {
        "title": "Rising error trend",
        "keywords": [],
        "metrics": ["error_count", "error_rate", "trend_error_rate"],
        "services": [],
        "action": "Open the error lines of the service, find the first new error template, and fix or "
                  "roll back the change that introduced it before the error rate crosses the threshold.",
        "explanation": "The error rate is increasing window after window - the classic 'errors grow "
                       "before a failure' pattern.",
        "confidence_source": "linear-trend slope and time-to-threshold forecast",
        "expected_recovery": "depends on cause; act before the forecast time-to-threshold",
    },
    "instance_lifecycle_delay": {
        "title": "Instance lifecycle failure / slow build",
        "keywords": ["seconds to spawn", "seconds to build", "vm paused", "pending task (spawning)"],
        "metrics": ["duration_s", "max_gap_s", "mean_gap_s", "seq_len", "max_spawn_time",
                    "instance_failure_probability", "stall_alert"],
        "services": ["nova-compute"],
        "action": "Inspect the compute host that runs the VM: hypervisor (libvirt/qemu) health, image "
                  "backend and disk I/O, host reachability. Migrate or rebuild the VM if it does not become "
                  "ACTIVE; stop scheduling new VMs to the host until the step time is back to ~13 s.",
        "explanation": "The VM's build (claim -> create image -> VM started -> network plugged -> active) took "
                       "much longer than on normal runs. The stalled step is 'Creating image -> VM started' "
                       "(normal ~13 s), i.e. the hypervisor/host side - consistent with the injected machine, "
                       "disk or network faults.",
        "confidence_source": "IsolationForest score / RandomForest failure probability",
        "expected_recovery": "2-10 min (rebuild / migrate the VM)",
    },
    "traffic_drop": {
        "title": "Traffic stopped / possible outage",
        "keywords": [],
        "metrics": ["log_volume_drop"],
        "services": [],
        "action": "Check that the service process is up and reachable (systemctl status, health endpoint), "
                  "then check its upstream dependencies (keystone, message queue, DB). Restart the service "
                  "if it hangs.",
        "explanation": "Log volume fell to less than half of its normal level within a minute - the service "
                       "or its clients stopped working.",
        "confidence_source": "negative z-score of log volume (statistical detector)",
        "expected_recovery": "5-15 min after restart",
    },
    "normal_spike": {
        "title": "Normal traffic spike (no action)",
        "keywords": [],
        "metrics": ["log_volume", "warning_count"],
        "services": [],
        "action": "No action needed - keep monitoring. Volume rose but errors and latency stayed normal.",
        "explanation": "A burst of activity (e.g. many VMs created at once, periodic cache audit) without "
                       "any change in errors or response time is expected behaviour.",
        "confidence_source": "rule: volume z > 3 but error/latency z <= 3",
        "expected_recovery": "n/a",
    },
}


def match_playbook(text: str = "", metric: str | list[str] | None = None, service: str | None = None,
                   classification: str | None = None, top: int = 4) -> list[str]:
    """Return the keys of the best-matching playbook entries (most specific first).

    Scoring: +2 if one of the finding's metrics is listed in the entry, +2 if one of its keywords
    occurs in the evidence text, +1 if the entry is specific to the given service.
    The generic "rising_error_trend" entry is only used when nothing more specific matches.

    Args:
        text: log messages / templates that belong to the finding (case ignored).
        metric: metric(s) or feature(s) that triggered the finding.
        service: the (root-cause) service.
        classification: 'normal_spike' or 'real_anomaly'.
        top: maximum number of entries to return.
    """
    if classification == "normal_spike":
        return ["normal_spike"]
    text = (text or "").lower()
    metrics = set([metric] if isinstance(metric, str) else (metric or []))
    scores = {}
    for key, p in PLAYBOOK.items():
        if key == "normal_spike":
            continue
        m_hit = bool(metrics & set(p["metrics"]))
        k_hit = any(k in text for k in p["keywords"])
        if not (m_hit or k_hit):
            continue
        if p["services"] and service and service not in p["services"] and not m_hit:
            continue
        scores[key] = 2 * m_hit + 2 * k_hit + (service in p["services"] if service else 0)
    if len(scores) > 1:
        scores.pop("rising_error_trend", None)
    ranked = sorted(scores, key=lambda k: -scores[k])
    return ranked[:top] or ["rising_error_trend"]
