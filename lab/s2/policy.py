"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    want = ceil((HEADROOM * arrival_rate + waiting / DRAIN_S) / capacity)
      * arrival_rate is estimated from what was served this second plus the change in
        the queue since the last decision (tasks/s).
      * the backlog is cleared within DRAIN_S seconds of capacity once workers are Ready.
      * the result is a TOTAL (ready + starting): workers already in cold start are counted
        once, so they are neither ignored nor requested a second time.
      * scale-down waits: keep the max recommendation of the last HOLD_COLD x cold_s
        seconds, because dropping a worker and re-adding it costs another cold start.
    """
    HEADROOM, DRAIN_S, HOLD_COLD = 1.25, 2.0, 1.0
    prev_waiting = mem.get("prev_waiting", obs.waiting)
    mem["prev_waiting"] = obs.waiting
    arrival_rate = max(0.0, obs.running + (obs.waiting - prev_waiting) / DECIDE_EVERY)

    need = (HEADROOM * arrival_rate + obs.waiting / DRAIN_S) / obs.capacity
    want = max(MIN_WORKERS, math.ceil(need))

    hist = mem.setdefault("recs", [])
    hist.append((obs.t, want))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= HOLD_COLD * obs.cold_s]
    if want < obs.ready + obs.starting:
        want = max(d for _, d in hist)
    return want


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
