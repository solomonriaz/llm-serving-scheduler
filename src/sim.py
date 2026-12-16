"""Iteration-level simulation of an LLM server, driven by a measured cost model.

The server holds at most `max_batch` running sequences. Each iteration:
1. the scheduler admits waiting requests into free slots (in its order);
   admitted prompts are prefilled together (one prefill call, padded to the
   longest prompt), and each admitted request's first token comes out of
   that prefill;
2. one decode step runs for every running sequence (padded to the longest
   context in the batch), producing one token each;
3. finished sequences leave.

Policies:
- static: wait until `max_batch` requests are queued (or the oldest has
  waited `timeout` s), run that batch to completion, admit nothing else
  meanwhile (classic request-level batching);
- fcfs: continuous batching (Orca, OSDI 2022), admission in arrival order;
- sjf-predicted: continuous batching, admission by shortest *predicted*
  output first;
- sjf-oracle: the same with the true output length (an upper bound for
  this kind of policy);
- sjf-predicted + aging: priority = predicted length - aging x waiting
  seconds, to bound starvation of long requests.

Times come from `cost`, the fitted model of real GPT-2 medium latencies
on this machine (see profile.py).
"""
import heapq

import numpy as np


class Cost:
    def __init__(self, decode_coef, prefill_coef):
        self.d, self.p = np.asarray(decode_coef), np.asarray(prefill_coef)

    def decode(self, batch, ctx):
        return self.d[0] + self.d[1] * batch + self.d[2] * batch * ctx

    def prefill(self, batch, length):
        return self.p[0] + self.p[1] * batch * length + self.p[2] * batch * length * length


def simulate(req, cost, policy, pred=None, max_batch=32, timeout=2.0, aging=0.0):
    n = len(req["arrival"])
    arr, prompt, output = req["arrival"], req["prompt"], req["output"]
    key = {"fcfs": arr, "static": arr, "sjf-oracle": output,
           "sjf-predicted": pred, "sjf-aging": pred}[policy]
    ttft = np.full(n, np.nan)
    done = np.full(n, np.nan)
    t = 0.0
    nxt = 0  # next arrival index
    waiting = []  # heap of (priority, arrival, idx) or list for aging
    running = {}  # idx -> tokens generated so far
    while nxt < n or waiting or running:
        if not waiting and not running:
            t = max(t, arr[nxt])
        while nxt < n and arr[nxt] <= t:
            heapq.heappush(waiting, (key[nxt], arr[nxt], nxt))
            nxt += 1
        if policy == "static":
            if not running:
                ready = len(waiting) >= max_batch or (waiting and t - min(w[1] for w in waiting) >= timeout - 1e-9)
                if not ready:
                    # advance to the next arrival or the timeout
                    oldest = min((w[1] for w in waiting), default=np.inf)
                    t = min(arr[nxt] if nxt < n else np.inf, oldest + timeout)
                    continue
                batch = [heapq.heappop(waiting)[2] for _ in range(min(max_batch, len(waiting)))]
                t += cost.prefill(len(batch), max(prompt[i] for i in batch))
                for i in batch:
                    ttft[i] = t
                    running[i] = 1
                steps = max(output[i] for i in batch) - 1
                L0 = max(prompt[i] for i in batch)
                b = len(batch)  # finished sequences keep their padded slot
                t += sum(cost.decode(b, L0 + s) for s in range(1, steps + 1))
                for i in batch:
                    done[i] = t  # a static batch returns when its longest member finishes
                running.clear()
                continue
        else:
            free = max_batch - len(running)
            if free > 0 and waiting:
                if policy == "sjf-aging" and aging > 0:
                    items = sorted(waiting, key=lambda w: w[0] - aging * (t - w[1]))
                    batch = [w[2] for w in items[:free]]
                    chosen = set(batch)
                    waiting = [w for w in waiting if w[2] not in chosen]
                    heapq.heapify(waiting)
                else:
                    batch = [heapq.heappop(waiting)[2] for _ in range(min(free, len(waiting)))]
                t += cost.prefill(len(batch), max(prompt[i] for i in batch))
                for i in batch:
                    ttft[i] = t
                    if output[i] == 1:
                        done[i] = t
                    else:
                        running[i] = 1
            if not running:
                continue
            ctx = max(prompt[i] + g for i, g in running.items())
            t += cost.decode(len(running), ctx)
            fin = []
            for i in running:
                running[i] += 1
                if running[i] >= output[i]:
                    fin.append(i)
            for i in fin:
                done[i] = t
                del running[i]
    return ttft - arr, done - arr


def summarise(req, ttft, e2e, slo_per_token=0.1, slo_base=1.0):
    """SLO: finish within slo_base + slo_per_token x output tokens."""
    out = req["output"]
    slo = slo_base + slo_per_token * out
    span = np.nanmax(e2e + req["arrival"]) - req["arrival"][0]
    # Backlog growing without bound (past capacity): the last third of
    # arrivals waits for its first token 1.5x longer than the middle third.
    # (A stable queue gives a ratio near 1; a linearly growing one, 5/3.)
    k = len(ttft) // 3
    unstable = bool(np.mean(ttft[2 * k:]) > 1.5 * np.mean(ttft[k:2 * k]) + 0.5)
    return {"unstable": float(unstable), "mean_latency_s": float(np.mean(e2e)), "p50_latency_s": float(np.median(e2e)),
            "p99_latency_s": float(np.percentile(e2e, 99)), "mean_ttft_s": float(np.mean(ttft)),
            "p99_ttft_s": float(np.percentile(ttft, 99)),
            "slo_attainment": float(np.mean(e2e <= slo)),
            "throughput_tokens_per_s": float(out.sum() / span),
            "p99_latency_long_requests_s": float(np.percentile(e2e[out >= np.percentile(out, 90)], 99))}
