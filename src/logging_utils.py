"""
Basic structured observability.

Writes one JSON line per turn to a log file (and optionally stdout in debug
mode) containing
"""
from __future__ import annotations

import json
import os
import time


class TraceLogger:
    def __init__(self, log_path: str = "logs/agent_trace.jsonl", echo: bool = False):
        self.log_path = log_path
        self.echo = echo
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def log(self, trace: dict) -> None:
        record = {"ts": time.time(), **trace}
        line = json.dumps(record, default=str)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            print(f"[trace] {line}")
