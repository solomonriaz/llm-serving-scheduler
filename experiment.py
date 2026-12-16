"""Scheduling an LLM endpoint with a cost model measured on real GPT-2.

    python experiment.py     # writes metrics.json; ~25 min on an M4

1. Profile gpt2-medium prefill and decode latency on this machine (MPS),
   fit a cost model, and check it on held-out shapes and on real
   end-to-end batched generation.
2. Simulate static batching, continuous batching (FCFS), and continuous
   batching with shortest-predicted-output-first admission (with and
   without aging), against the same policy with true lengths.
3. Sweep how predictable output length is, to see how good a length
   predictor must be.

Every number in the README comes from metrics.json.
"""
import json
import os
import pathlib
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from src.profile import MODEL, device, fit, free, load, predict, profile, sync
from src.sim import Cost, simulate, summarise
from src.workload import SHIFTED, TRAIN, Mix, features, requests

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
LOADS = (0.5, 0.8, 1.0, 1.2)
SEEDS = (0, 1, 2)
N = 3000
POLICIES = ("static", "fcfs", "sjf-predicted", "sjf-aging", "sjf-oracle")
HELD_OUT_LENGTHS = (128, 512)
AGING_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def measure(model, dev):
    """Timings are only meaningful on an otherwise idle machine: the load
    average before profiling is recorded next to them."""
    path = DATA / "profile.json"
    if path.exists():
        return json.loads(path.read_text())
    load_before = os.getloadavg()
    prof = profile(model, dev)
    prof["load_average_before"] = load_before
    path.write_text(json.dumps(prof, indent=1))
    return prof


def check_fit(rows):
    out = {}
    for op in ("decode", "prefill"):
        train = [r for r in rows if r["tokens"] not in HELD_OUT_LENGTHS]
        test = [r for r in rows if r["op"] == op and r["tokens"] in HELD_OUT_LENGTHS]
        c = fit(train, op)
        pred = predict(c, op, [r["batch"] for r in test], [r["tokens"] for r in test])
        y = np.array([r["seconds"] for r in test])
        out[op] = {"held_out_mape": float(np.mean(np.abs(pred - y) / y)),
                   "held_out_max_ape": float(np.max(np.abs(pred - y) / y)),
                   "coef_all_shapes": fit(rows, op).tolist()}
    return out


def real_static_batches(cost, model, dev, n_batches=6, batch=8, max_out=96):
    """Real HF generate on padded static batches vs the cost model's estimate."""
    import torch
    r = requests(TRAIN, n_batches * batch, 1.0, 123)
    rows = []
    with torch.inference_mode():
        warm = torch.randint(0, 50000, (2, 16), device=dev)
        model.generate(warm, attention_mask=torch.ones_like(warm), max_new_tokens=4, min_new_tokens=4,
                       do_sample=False, pad_token_id=50256)  # warm-up
        for k in range(n_batches):
            idx = slice(k * batch, (k + 1) * batch)
            L = int(r["prompt"][idx].max())
            steps = int(min(r["output"][idx].max(), max_out))
            ids = torch.randint(0, 50000, (batch, L), device=dev)
            sync(dev)
            t0 = time.perf_counter()
            model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps, min_new_tokens=steps,
                           do_sample=False, pad_token_id=50256)
            sync(dev)
            real = time.perf_counter() - t0
            est = cost.prefill(batch, L) + sum(cost.decode(batch, L + s) for s in range(1, steps))
            rows.append({"prompt_len": L, "new_tokens": steps, "real_s": real, "model_s": float(est)})
            free(dev)
    ratio = [x["real_s"] / x["model_s"] for x in rows]
    return {"batches": rows, "real_over_model_mean": float(np.mean(ratio)),
            "real_over_model_min": float(min(ratio)), "real_over_model_max": float(max(ratio))}


def predictor():
    tr = requests(TRAIN, 20_000, 1.0, 100)
    m = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(features(tr), np.log(tr["output"]))
    return m


def quality(m, req):
    p = m.predict(features(req))
    return {"spearman": float(spearmanr(p, req["output"]).statistic),
            "mae_log": float(np.mean(np.abs(p - np.log(req["output"]))))}


def capacity(cost, ttft_slo=2.0):
    """Capacity = the highest arrival rate (requests/s) at which continuous
    batching with FCFS keeps the mean time to first token within
    `ttft_slo` seconds on the training mix (a goodput-style definition;
    found by bisection on the rate). Loads are fractions of this."""
    def ok(rate):
        r = requests(TRAIN, N, rate, 99)
        ttft, _ = simulate(r, cost, "fcfs")
        return np.mean(ttft) <= ttft_slo
    lo, hi = 0.05, 0.1
    while ok(hi):
        lo, hi = hi, hi * 2
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def choose_aging(cost, m, lam):
    """Aging rate for sjf-aging, on a tuning seed at load 1.2: the lowest mean
    latency whose p99 stays within 1.5x of FCFS's p99."""
    r = requests(TRAIN, N, 1.2 * lam, 100)
    pred = m.predict(features(r))
    base = summarise(r, *simulate(r, cost, "fcfs"))
    best = None
    for a in AGING_GRID:
        s = summarise(r, *simulate(r, cost, "sjf-aging", pred=pred, aging=a))
        ok = s["p99_latency_s"] <= 1.5 * base["p99_latency_s"]
        if ok and (best is None or s["mean_latency_s"] < best[1]):
            best = (a, s["mean_latency_s"])
    return best[0] if best else 1.0


def main():
    DATA.mkdir(exist_ok=True)
    dev = device()
    model = load(dev)
    prof = measure(model, dev)
    free(dev)
    fitcheck = check_fit(prof["rows"])
    cost = Cost(fitcheck["decode"]["coef_all_shapes"], fitcheck["prefill"]["coef_all_shapes"])
    real = []
    for _ in range(2):  # twice, to see how repeatable real timings are on this machine
        load_before = os.getloadavg()
        rr = real_static_batches(cost, model, dev)
        rr["load_average_before"] = load_before
        real.append(rr)
        print("real vs model", rr["real_over_model_mean"], "load", load_before, flush=True)
    del model
    free(dev)
    m = predictor()
    lam = capacity(cost)
    aging = choose_aging(cost, m, lam)
    print("capacity req/s", lam, "aging", aging, flush=True)
    results = []
    for mix_name, mix, burst in (("train mix, Poisson", TRAIN, False), ("train mix, bursty", TRAIN, True),
                                 ("shifted mix (held out), Poisson", SHIFTED, False)):
        for rho in LOADS:
            for seed in SEEDS:
                r = requests(mix, N, rho * lam, seed, burst=burst)
                pred = m.predict(features(r))
                for pol in POLICIES:
                    s = summarise(r, *simulate(r, cost, pol, pred=pred, aging=aging))
                    results.append({"workload": mix_name, "load": rho, "seed": seed, "policy": pol, **s})
            print(mix_name, rho, flush=True)
    # How predictable must output length be? Training-mix workload at load 1.2, where order matters.
    sweep = []
    for noise in (0.05, 0.25, 0.5, 1.0, 2.0, 100.0):
        mix = Mix(hint_noise=noise)
        tr = requests(mix, 20_000, 1.0, 100)
        mm = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(features(tr), np.log(tr["output"]))
        lat = {p: [] for p in ("fcfs", "sjf-predicted", "sjf-oracle")}
        rho = []
        for seed in SEEDS:
            r = requests(mix, N, 1.2 * lam, seed)
            pred = mm.predict(features(r))
            rho.append(spearmanr(pred, r["output"]).statistic)
            for p in lat:
                lat[p].append(summarise(r, *simulate(r, cost, p, pred=pred))["mean_latency_s"])
        f, s, o = (float(np.mean(lat[p])) for p in ("fcfs", "sjf-predicted", "sjf-oracle"))
        sweep.append({"hint_noise": noise, "spearman": float(np.mean(rho)), "fcfs": f, "sjf_predicted": s,
                      "sjf_oracle": o, "share_of_oracle_gain": (f - s) / (f - o) if f - o > 1e-9 else None})
        print(sweep[-1], flush=True)
    summary = {}
    for w in sorted({r["workload"] for r in results}):
        for rho in LOADS:
            for pol in POLICIES:
                rs = [r for r in results if r["workload"] == w and r["load"] == rho and r["policy"] == pol]
                summary.setdefault(w, {}).setdefault(str(rho), {})[pol] = {
                    k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ("workload", "load", "seed", "policy")}
    metrics = {"model": MODEL, "device": prof["device"], "torch": prof["torch"], "profile": prof["rows"],
               "cost_model_check": fitcheck, "real_static_batches": real,
               "capacity_requests_per_s": lam, "aging": aging,
               "predictor_quality": {"train mix": quality(m, requests(TRAIN, 5000, 1, 7)),
                                     "shifted mix": quality(m, requests(SHIFTED, 5000, 1, 7))},
               "summary": summary, "predictability_sweep": sweep, "runs": results}
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    main()
