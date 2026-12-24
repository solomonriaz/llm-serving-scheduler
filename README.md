# Scheduling an LLM endpoint: batching, length prediction and starvation

[![tests](https://github.com/solomonriaz/llm-serving-scheduler/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/llm-serving-scheduler/actions/workflows/tests.yml)

An inference server has more requests than GPU slots, and it chooses which waiting request to start next. Output lengths vary 100-fold (a one-word classification vs a 500-token essay), so the order matters. The usual proposal is shortest-job-first using a *predicted* output length.

This repo answers four questions:

- How much does continuous batching buy over static batching?
- When does length-aware admission help?
- What does it cost the long requests?
- How good does the length predictor have to be?

**The cost of every step is measured, not assumed.** It comes from a cost model fitted to real GPT-2 medium (355M parameters) prefill and decode timings on an Apple M4 GPU, which drives an iteration-level simulator.

**Result.**

- **Continuous batching is not optional.** Static batching (wait for 32 requests, run them to the longest output) falls behind without bound even at half the load continuous batching sustains.
- **Shortest-predicted-first changes nothing below capacity.** At or below capacity, every continuous policy gives the same mean latency to within 2%: a queue rarely forms when 32 slots are free.
- **Past capacity, it cuts mean latency 2.5×** (280 → 112 s at 1.2× capacity). Its p99 latency is **3.7× worse**, because long requests starve; the backlog piles up on them instead of on everyone. A small aging term recovers most of the p99 and keeps a 1.8× mean gain.
- **The predictor needs very little.** A predictor that sees only metadata (task type, prompt length, max_tokens) gets **88%** of the gain of knowing true lengths. It still works on a held-out traffic mix with 1.5× longer outputs.
- **These ratios are robust; the absolute seconds are not.** The ratios move by under 5% across three separate GPU profiles, while the profiles' capacities differ 2× (0.51–1.12 requests/s). This laptop's timings vary that much from run to run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Shortest first helps the average and hurts the slowest requests. first come, first served 280.5 average, 597.7 p99; shortest predicted first 112.0 average, 2,206.2 p99; shortest first + aging 152.8 average, 880.8 p99">
</picture>

## Method

**Measured costs** ([`src/profile.py`](src/profile.py)). gpt2-medium in fp16 on MPS, with synchronised timers, warm-up, and the median of repeats.

- **Prefill:** batch b × prompt length L.
- **Decode step:** one token for each of b sequences over a KV cache of length L.
- **Grid:** b ∈ {1, 2, 4, 8, 16, 32}, L ∈ {32, 128, 256, 512, 768}.
- **Fitted cost model** (non-negative least squares on relative error):

      decode(b, L)  = c0 + c1·b + c2·b·L
      prefill(b, L) = c0 + c1·b·L + c2·b·L²

- **Checks:**
  - fitting on the grid without L ∈ {128, 512} and predicting those held-out shapes;
  - real end-to-end `generate()` on 6 static batches (8 requests, up to 96 new tokens), run twice.

**Workload** ([`src/workload.py`](src/workload.py)). Poisson arrivals, or "bursty": the rate alternates 2× and 0.5× every minute, with the same mean. Five task types:

| task | share | prompt (median tokens) | output (median tokens) |
|---|---|---|---|
| classify | 20% | 120 | 4 |
| extract | 15% | 300 | 40 |
| chat | 35% | 60 | 120 |
| summarise | 15% | 600 | 90 |
| write | 15% | 40 | 320 |

- Output length is log-normal around the task's median, capped by the request's max_tokens.
- Each request carries a noisy "hint" of its own length, standing in for words like "in one word" or "write a detailed…". The noise is swept.
- **Held-out mix:** more long-form tasks (35% "write"), prompts 1.3× longer and every output 1.5× longer. The predictor is *not* retrained for it.

**Length predictor.** A gradient-boosted regressor on (task, log prompt length, log max_tokens, hint), trained on 20,000 training-mix requests to predict log output length.

| | Spearman ρ with true length |
|---|---|
| training mix | 0.94 |
| held-out mix | 0.93 |

**Simulator** ([`src/sim.py`](src/sim.py)). 32 slots. Each iteration:

- admit waiting requests into free slots, in the policy's order, and prefill them together, padded to the longest prompt;
- run one decode step for all running sequences, padded to the longest context, as dense KV caches are.

Policies:

- **static**: request-level batching, with a 2 s timeout for partial batches;
- **FCFS**: continuous batching, as in [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu);
- **SJF-predicted**: continuous batching, admitting the shortest predicted output first;
- **SJF + aging**: priority = predicted log length − a × waiting seconds. Here a = 0.003, chosen on a tuning seed as the best mean latency whose p99 stays within 1.5× of FCFS's;
- **SJF-oracle**: true lengths, an upper bound for this kind of policy.

**Load.** Capacity is the highest arrival rate at which FCFS keeps the mean time to first token within 2 s on the training mix, found by bisection (a goodput-style definition). Loads are 0.5–1.2× that.

- 3,000 requests × 3 seeds per cell.
- A run is flagged *unstable* when its backlog grows: the last third of arrivals waits 1.5× longer for a first token than the middle third.

## Results

From `metrics.json` (capacity 0.62 requests/s). Mean / p99 end-to-end latency in seconds, averaged over 3 seeds.

**Training mix, Poisson arrivals:**

| load | static | FCFS | SJF-predicted | SJF + aging | SJF-oracle |
|---|---|---|---|---|---|
| 0.5 | 6,293 / 12,493 (unstable) | 4.0 / 21.9 | 4.0 / 21.9 | 4.0 / 21.9 | 4.0 / 21.9 |
| 0.8 | 8,173 / 15,949 (unstable) | 6.6 / 43.3 | 6.6 / 43.3 | 6.6 / 43.3 | 6.6 / 43.3 |
| 1.0 | 8,907 / 17,355 (unstable) | 13.5 / 103.5 | 13.4 / 103.5 | 13.4 / 103.5 | 13.4 / 103.5 |
| 1.2 | 9,242 / 18,118 (unstable) | 280.5 / 597.7 (unstable in 2 of 3 seeds) | **112.0** / 2,206.2 | 152.8 / 880.8 (unstable in 2 of 3 seeds) | 108.0 / 2,193.9 |

**Held-out mix (longer outputs), Poisson arrivals.** Loads are still relative to the training-mix capacity, so the same request rate is now past capacity from 0.8 up:

| load | FCFS | SJF-predicted | SJF + aging | SJF-oracle |
|---|---|---|---|---|
| 0.5 | 15.3 / 88.7 | 15.3 / 88.7 | 15.3 / 88.7 | 15.3 / 88.7 |
| 0.8 | 1,095.9 / 2,114.7 (unstable) | **475.4** / 6,135.3 | 875.1 / 2,334.5 (unstable) | 457.7 / 5,613.7 |
| 1.0 | 1,697.0 / 3,281.8 (unstable) | **742.5** / 5,907.5 | 1,374.2 / 3,415.2 (unstable) | 698.6 / 5,759.5 |

Bursty arrivals behave like Poisson, a little worse at each load. At load 1.0, FCFS averages 21.7 s and SJF-predicted 21.3 s; at 1.2, 255.1 s vs 112.1 s.

**What to take from it.**

- **Static batching cannot keep up at any load tested.**
  - Every batch waits for its longest member (up to 512 tokens) and pads every sequence to it, and nothing new starts meanwhile.
  - Its throughput is 14 tokens/s against FCFS's 64 tokens/s at load 1.0, so its queue grows without bound even at half load.
- **Below capacity, admission order does not matter.** With 32 slots, a request almost never waits for one when the server is below capacity. Every continuous policy then gives the same mean latency, to within 2% at load 1.0, Poisson or bursty.
- **Past capacity, SJF trades the tail for the mean.**
  - Serving short requests first keeps the short majority fast: at 1.2×, the mean falls from 280.5 s to 112.0 s and the mean time to first token from 233.7 s to 66.8 s.
  - The cost is that long requests wait behind every new short one. The p99 rises from 598 s to 2,206 s, and for the longest 10% of requests from 685 s to 3,524 s.
  - The "stable" flag is misleading for SJF. Its backlog does grow, but only the long requests sit in it, so the flag doesn't fire.
- **Aging is the knob between the two.** a = 0.003 keeps a 1.8× mean gain (152.8 s) with p99 at 1.47× FCFS's (880.8 s).
- **How good the predictor needs to be**, at 1.2× load (FCFS 280.5 s, perfect knowledge 108.0 s):

| hint noise (s.d., log scale) | Spearman ρ | mean latency (s) | share of the oracle's gain |
|---|---|---|---|
| 0.05 | 0.996 | 106.3 | 101% |
| 0.5 (default) | 0.949 | 112.0 | 98% |
| 2.0 | 0.877 | 124.9 | 90% |
| no hint (metadata only) | 0.852 | 129.4 | 88% |

  Ranking is all SJF needs, and task type plus max_tokens already rank most requests.
  - Above 100%, the predictor's ordering happened to beat true lengths, which can occur because prefill cost depends on prompt length, not output.
- **The held-out mix keeps the ranking.** Outputs are 1.5× longer, but the predictor still orders them well (ρ = 0.93). SJF-predicted gets 96% of the oracle's gain at load 1.0: 742.5 s vs 698.6 s, from FCFS's 1,697.0 s.

**How well the cost model fits.** These are the main run's numbers.

- **Held-out shapes:** mean absolute error 34% for decode and 23% for prefill.
- **Real end-to-end generation:** on the 6 batches, run twice, real/model averaged 1.06 and 0.98, but individual batches ranged from 0.81 to 1.89. The same batch, timed twice, took 24.7 s once and 10.9 s the other time.

This laptop's GPU timings are that noisy (background load, memory pressure on a 16 GB machine, clocks), so absolute seconds and the capacity are approximate.

**Robustness check.** [`tools/compare_profiles.py`](tools/compare_profiles.py) re-reads the whole experiment run on three separate profiles: the main run and two earlier ones in `runs/`. The earlier ones are profile A, the quietest (held-out error 9% decode, 15% prefill), and profile B, measured while the machine was busy after a restart. Results go to `profile_robustness.json`.

| | main | profile A | profile B |
|---|---|---|---|
| capacity (requests/s) | 0.62 | 1.12 | 0.51 |
| mean latency at 1.2×, FCFS / SJF-predicted | 2.50× | 2.55× | 2.61× |
| p99 at 1.2×, SJF-predicted / FCFS | 3.69× | 3.73× | 3.71× |
| held-out mix at 1.0×, FCFS / SJF-predicted | 2.29× | 2.29× | 2.33× |
| oracle gain with metadata only | 88% | 89% | 87% |
| static unstable at every load | yes | yes | yes |

## Run it

Python 3.12+. The model (about 1.5 GB) is downloaded from Hugging Face on first use.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                       # 7 tests, ~5 s; no model needed
python experiment.py            # ~25 min on an M4; writes metrics.json
python tools/compare_profiles.py
```

Run the experiment on an otherwise idle machine. The load average before each timing phase is saved in `metrics.json`.

The tests check:

- one-request latency arithmetic;
- that SJF matches Smith's rule (optimal mean completion time) on one slot;
- continuous vs static batching;
- that every request finishes after it arrives, under every policy;
- recovery of the cost-model coefficients;
- the workload shift;
- static batching flushing a partial batch after its timeout. A floating-point edge case once left the simulator waiting there forever.

## Limitations

- **The model is small, and so is the GPU.** On a datacentre GPU with a 7–70B model, the prefill/decode balance, memory limits and capacity are all different. The *shape* of the results (order is irrelevant below capacity; SJF trades tail for mean beyond it) is the transferable part.
- **The serving engine is simple.** Dense padded KV caches and no chunked prefill, paged attention or preemption. Engines such as vLLM change the costs, which is exactly why this measures costs instead of assuming them, but these measurements come from Hugging Face `generate`-style execution.
- **The workload is synthetic.** Real length predictors work from prompt text; the noisy "hint" stands in for that, and its noise is swept rather than learnt.
- **No admission control.** Past capacity, a real service sheds or rate-limits load; here every request waits. The latencies at 1.2× are queueing time, not something to engineer for.

## Data

No datasets. The workload is simulated from seeds; the timings are measured on the GPT-2 medium weights.

## License

MIT
