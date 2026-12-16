import numpy as np

from src.profile import design, fit, predict
from src.sim import Cost, simulate
from src.workload import SHIFTED, TRAIN, features, requests

UNIT = Cost([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])  # every decode step takes 1 s, prefill is free


def reqs(arrival, prompt, output):
    a = np.asarray(arrival, float)
    return {"arrival": a, "prompt": np.asarray(prompt), "output": np.asarray(output),
            "task": np.zeros(len(a), int), "max_tokens": np.full(len(a), 512), "hint": np.zeros(len(a))}


def test_single_request_latency():
    r = reqs([0.0], [10], [5])
    ttft, e2e = simulate(r, UNIT, "fcfs")
    assert ttft[0] == 0.0 and e2e[0] == 4.0  # first token from prefill, then 4 decode steps


def test_sjf_minimises_mean_latency_on_one_slot():
    """All jobs at t=0 on one slot: shortest-first is optimal for the mean
    (Smith's rule), and FCFS in a bad order is worse."""
    out = [9, 1, 5, 3]
    r = reqs([0, 0, 0, 0], [1] * 4, out)
    _, fcfs = simulate(r, UNIT, "fcfs", max_batch=1)
    _, sjf = simulate(r, UNIT, "sjf-oracle", max_batch=1)
    best = np.mean(np.cumsum(sorted(np.array(out) - 1)))  # each job's decode steps, run back to back
    assert np.isclose(sjf.mean(), best) and fcfs.mean() > sjf.mean()


def test_continuous_beats_static_on_mixed_lengths():
    r = requests(TRAIN, 400, 8, 0)
    cost = Cost([0.02, 0.0005, 1e-7], [0.01, 2e-5, 1e-8])
    _, st = simulate(r, cost, "static")
    _, co = simulate(r, cost, "fcfs")
    assert co.mean() < st.mean()


def test_every_request_finishes_after_it_arrives():
    r = requests(TRAIN, 300, 20, 1, burst=True)
    cost = Cost([0.02, 0.0005, 1e-7], [0.01, 2e-5, 1e-8])
    pred = np.log(r["output"])
    for pol in ("static", "fcfs", "sjf-predicted", "sjf-oracle", "sjf-aging"):
        ttft, e2e = simulate(r, cost, pol, pred=pred, aging=1.0)
        assert np.all(np.isfinite(e2e)) and np.all(ttft >= 0) and np.all(e2e >= ttft - 1e-9)


def test_cost_fit_recovers_coefficients():
    rows = []
    true = {"decode": np.array([0.01, 0.002, 3e-6]), "prefill": np.array([0.02, 1e-5, 2e-8])}
    for op in true:
        for b in (1, 4, 16):
            for L in (32, 256, 768):
                rows.append({"op": op, "batch": b, "tokens": L, "seconds": float(design(op, b, L) @ true[op])})
    for op in true:
        c = fit(rows, op)
        assert np.allclose(c, true[op], rtol=1e-6)
        assert np.isclose(predict(c, op, 8, 100), design(op, 8, 100) @ true[op])


def test_workload_shift_is_longer():
    a, b = requests(TRAIN, 5000, 1, 0), requests(SHIFTED, 5000, 1, 0)
    assert b["output"].mean() > 1.3 * a["output"].mean()
    assert features(a).shape == (5000, 8)


def test_static_batch_flushes_a_partial_batch_after_the_timeout():
    """A lone request must be served once the batching timeout passes, for
    arrival times where floating-point rounding makes t - arrival fall just
    short of the timeout."""
    for a in (0.1, 1e3 + 0.3, 12345.678):
        r = reqs([a], [10], [3])
        ttft, e2e = simulate(r, UNIT, "static", timeout=2.0)
        assert np.isclose(ttft[0], 2.0) and np.isclose(e2e[0], 4.0)
