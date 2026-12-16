"""Do the conclusions depend on which GPU profile the cost model came from?

    python tools/compare_profiles.py   # writes profile_robustness.json

Timings on a laptop GPU vary from run to run (background load, memory
pressure, clocks). The experiment was run end to end on three separate
profiles of the same model on the same machine:
- metrics.json: the main run;
- runs/profile_A_metrics.json: an earlier profile (its real-generation
  check was not repeated in that run);
- runs/profile_B_metrics.json: a profile taken while the machine was still
  busy after a restart (load average ~17 over 15 minutes).
This prints the scheduling ratios the README relies on, for each.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = {"main": ROOT / "metrics.json", "profile A": ROOT / "runs/profile_A_metrics.json",
         "profile B": ROOT / "runs/profile_B_metrics.json"}


def ratios(m):
    s = m["summary"]
    tr, ho = s["train mix, Poisson"]["1.2"], s["shifted mix (held out), Poisson"]["1.0"]
    sw = {x["hint_noise"]: x["share_of_oracle_gain"] for x in m["predictability_sweep"]}
    return {
        "capacity_requests_per_s": m["capacity_requests_per_s"],
        "cost_model_held_out_mape": {op: v["held_out_mape"] for op, v in m["cost_model_check"].items()},
        "train_load1.2_mean_latency_fcfs_over_sjf_predicted": tr["fcfs"]["mean_latency_s"] / tr["sjf-predicted"]["mean_latency_s"],
        "train_load1.2_p99_latency_sjf_predicted_over_fcfs": tr["sjf-predicted"]["p99_latency_s"] / tr["fcfs"]["p99_latency_s"],
        "held_out_load1.0_mean_latency_fcfs_over_sjf_predicted": ho["fcfs"]["mean_latency_s"] / ho["sjf-predicted"]["mean_latency_s"],
        "share_of_oracle_gain_metadata_only": sw[100.0],
        "share_of_oracle_gain_hint_noise_0.5": sw[0.5],
        "static_unstable_at_every_load": all(v["static"]["unstable"] == 1.0 for w in s.values() for v in w.values()),
    }


if __name__ == "__main__":
    out = {k: ratios(json.loads(f.read_text())) for k, f in FILES.items()}
    (ROOT / "profile_robustness.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
