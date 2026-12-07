"""Agent 1 - ParserAgent: turns raw OpenStack log lines into a structured table.

Real line format (verified on the data):
    <source_file> <date> <time> <pid> <LEVEL> <component> [<req-id> <user> <tenant> - - -] <message>
The bracket block is "[-]" for some lines and missing for multi-line Python tracebacks.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger("ParserAgent")

# --- regular expressions (designed from the real file heads, see docs/EXPLANATION.md)
HEADER_RE = (r"^(?P<source_file>\S+) (?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}:\d{2}:\d{2}\.\d+) "
             r"(?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+) ?(?P<rest>.*)$")
CONTEXT_RE = r"^\[(?P<ctx>[^\]]*)\] ?(?P<message>.*)$"
HTTP_RE = (r'"(?P<http_method>[A-Z]+) (?P<url_path>\S+) HTTP/[\d.]+" '
           r"status: (?P<status>\d+) len: (?P<resp_len>\d+) time: (?P<resp_time>[\d.]+)")
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
INSTANCE_RE = rf"\[instance: (?P<iid>{UUID})\]"
# fall-backs so that nova-api lines can be linked to an instance as well
URL_INSTANCE_RE = rf"/servers/(?P<iid>{UUID})"
EVENT_INSTANCE_RE = rf"for instance (?P<iid>{UUID})"

# --- template masking rules, applied in this order
MASKS = [
    (re.compile(r"changes-since=[^&\s\"]+"), "changes-since=<*>"),  # url-encoded timestamps in queries
    (re.compile(r"req-" + UUID), "<*>"),
    (re.compile(UUID), "<*>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<*>"),        # IPv4
    (re.compile(r"\b[0-9a-f]{12,}\b"), "<*>"),                  # long hex ids (tenants, image hashes)
    (re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?"), "<*>"),         # numbers (but not the 2 in "v2")
]


def make_template(message: str) -> str:
    """Mask variable parts (ids, IPs, numbers) of a message so similar lines share a template."""
    for pattern, repl in MASKS:
        message = pattern.sub(repl, message)
    return re.sub(r"\s+", " ", message).strip()


def load_labels(path: Path = config.LABEL_FILE) -> set[str]:
    """Read the anomalous instance ids from anomaly_labels.txt (one UUID per line)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return set(re.findall(UUID, text))


class ParserAgent:
    """Agent 1: parse raw logs -> structured DataFrame with templates and labels."""

    def __init__(self, log_files: dict[str, Path] | None = None):
        self.log_files = log_files or config.LOG_FILES
        self.stats: dict = {}

    def _parse_file(self, run: str, path: Path) -> tuple[pd.DataFrame, int]:
        """Parse one file. Returns (parsed rows, number of unparsed lines)."""
        lines = pd.Series(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
        lines = lines[lines.str.strip() != ""]
        head = lines.str.extract(HEADER_RE)
        ok = head["source_file"].notna()
        df = head[ok].copy()
        df["raw"] = lines[ok]
        df["run"] = run
        df["line_no"] = df.index + 1

        ctx = df["rest"].str.extract(CONTEXT_RE)
        has_ctx = ctx["ctx"].notna()
        df["message"] = ctx["message"].where(has_ctx, df["rest"])
        df["request_id"] = ctx["ctx"].str.extract(r"^(req-\S+)")[0]

        df["service"] = df["source_file"].str.extract(r"^(nova-[a-z]+)")[0]
        df["timestamp"] = pd.to_datetime(df["date"] + " " + df["time"], format="%Y-%m-%d %H:%M:%S.%f")
        df["pid"] = df["pid"].astype(int)

        iid = df["message"].str.extract(INSTANCE_RE)["iid"]
        iid = iid.fillna(df["message"].str.extract(URL_INSTANCE_RE)["iid"])
        iid = iid.fillna(df["message"].str.extract(EVENT_INSTANCE_RE)["iid"])
        df["instance_id"] = iid

        http = df["message"].str.extract(HTTP_RE)
        df["http_method"] = http["http_method"]
        df["url_path"] = http["url_path"]
        df["status"] = pd.to_numeric(http["status"]).astype("Int64")
        df["resp_time"] = pd.to_numeric(http["resp_time"])
        return df.drop(columns=["date", "time", "rest"]), int((~ok).sum())

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Parse all files, build templates, attach labels, save outputs.

        Returns:
            parsed: one row per log line (see docs/EXPLANATION.md for the schema)
            templates: template_id, template, count
        """
        frames, total_lines, unparsed = [], 0, 0
        for run, path in self.log_files.items():
            df, bad = self._parse_file(run, path)
            frames.append(df)
            total_lines += len(df) + bad
            unparsed += bad
            log.info("parsed %s: %s lines (%s unparsed)", path.name, f"{len(df):,}", bad)
        parsed = pd.concat(frames, ignore_index=True)

        parsed["template"] = parsed["message"].map(make_template)
        counts = parsed["template"].value_counts()
        tid = {t: f"T{i + 1:03d}" for i, t in enumerate(counts.index)}  # T001 = most frequent
        parsed["template_id"] = parsed["template"].map(tid)
        templates = pd.DataFrame({"template_id": [tid[t] for t in counts.index],
                                  "template": counts.index, "count": counts.values})

        labels = load_labels()
        parsed["label"] = parsed["instance_id"].isin(labels).astype(int)
        parsed = parsed.sort_values(["run", "timestamp", "line_no"]).reset_index(drop=True)

        cols = ["run", "source_file", "line_no", "service", "timestamp", "pid", "level", "component",
                "request_id", "instance_id", "http_method", "url_path", "status", "resp_time",
                "message", "template_id", "template", "label", "raw"]
        parsed = parsed[cols]

        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        parsed.to_parquet(config.PARSED_PATH, index=False)
        templates.to_csv(config.TEMPLATES_PATH, index=False)

        self.stats = {
            "total_lines": total_lines,
            "parsed_lines": len(parsed),
            "unparsed_lines": unparsed,
            "parse_rate": round(len(parsed) / total_lines, 6),
            "n_templates": len(templates),
            "n_labelled_instances": len(labels),
            "n_instances": int(parsed["instance_id"].nunique()),
            "lines_per_run": parsed["run"].value_counts().to_dict(),
            "time_range": {r: [str(g.min()), str(g.max())] for r, g in parsed.groupby("run")["timestamp"]},
            "levels": parsed["level"].value_counts().to_dict(),
        }
        config.PARSER_STATS_PATH.write_text(json.dumps(self.stats, indent=2))
        log.info("parsed %s lines (%.4f%% success), %d templates, %d instances, %d labelled anomalous",
                 f"{len(parsed):,}", 100 * self.stats["parse_rate"], len(templates),
                 self.stats["n_instances"], len(labels))
        return parsed, templates


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    ParserAgent().run()
