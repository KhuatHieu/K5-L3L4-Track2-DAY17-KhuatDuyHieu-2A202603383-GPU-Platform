"""Reproduce Section 2 policy_cpu vs policy_queue replay across T_cold values."""
from __future__ import annotations

import json
from pathlib import Path

from lab.s2.policy import policy_cpu, policy_queue
from lab.s2.sim import replay

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    s1 = json.loads((ROOT / "results" / "s1.json").read_text(encoding="utf-8"))
    cold_values = [round(float(s1["T_cold_s"]), 3), 15.0, 40.0]
    print(f"{'T_cold (s)':>10} | {'cpu p95':>7} {'cpu cost':>10} | {'queue p95':>9} {'queue ws':>8} {'queue cost':>10}")
    print("-" * 68)
    for c in cold_values:
        rc = replay(policy_cpu, 1848, c)
        rq = replay(policy_queue, 1848, c)
        print(
            f"{c:10.3f} | {rc['p95_wait_s']:7.0f} {rc['cost']:10.1f} | "
            f"{rq['p95_wait_s']:9.0f} {rq['worker_seconds']:8.0f} {rq['cost']:10.1f}"
        )


if __name__ == "__main__":
    main()
