"""Synthetic request streams for an LLM endpoint.

Each request has an arrival time, a prompt length, an output length, and
features a router can see before running it: task type, prompt length,
the client's max_tokens setting, and a noisy "hint" (e.g. a phrase like
"in one word" or "write a detailed..."), which carries information about
the output length.

Output length = clip(lognormal around a task-specific median x a per-request
factor, 1, max_tokens). How predictable output length is depends on the
hint's noise; `hint_noise` sets it, and the experiment sweeps it.

Mixes:
- TRAIN / TEST: the same mix of tasks (chat-heavy);
- SHIFTED (held out): more long-form tasks, longer prompts, and every
  task's median output 1.5x longer than in training.
"""
from dataclasses import dataclass, field

import numpy as np

# task: (share, prompt median, output median, output sigma)
TASKS = {
    "classify": (0.20, 120, 4, 0.5),
    "extract": (0.15, 300, 40, 0.6),
    "chat": (0.35, 60, 120, 0.8),
    "summarise": (0.15, 600, 90, 0.5),
    "write": (0.15, 40, 320, 0.6),
}
MAX_TOKENS = 512
MAX_PROMPT = 768


@dataclass
class Mix:
    shares: dict = field(default_factory=lambda: {k: v[0] for k, v in TASKS.items()})
    prompt_scale: float = 1.0
    output_scale: float = 1.0
    hint_noise: float = 0.5


TRAIN = Mix()
SHIFTED = Mix(shares={"classify": 0.1, "extract": 0.1, "chat": 0.25, "summarise": 0.2, "write": 0.35},
              prompt_scale=1.3, output_scale=1.5)
NAMES = list(TASKS)


def requests(mix: Mix, n, rate, seed, burst=False):
    """n requests; Poisson arrivals at `rate` per second (or, if burst, rate
    alternating x2 / x0.5 every 60 s, same mean). Returns a dict of arrays."""
    rng = np.random.default_rng(seed)
    p = np.array([mix.shares[k] for k in NAMES])
    task = rng.choice(len(NAMES), n, p=p / p.sum())
    pmed = np.array([TASKS[k][1] for k in NAMES])[task] * mix.prompt_scale
    omed = np.array([TASKS[k][2] for k in NAMES])[task] * mix.output_scale
    osig = np.array([TASKS[k][3] for k in NAMES])[task]
    prompt = np.clip(np.round(pmed * rng.lognormal(0, 0.5, n)), 4, MAX_PROMPT).astype(int)
    latent = rng.normal(0, osig)  # the request-specific part of the output length
    max_tok = rng.choice([64, 256, 512, 512], n)
    max_tok = np.where(task == 0, 16, max_tok)
    output = np.clip(np.round(omed * np.exp(latent)), 1, np.minimum(max_tok, MAX_TOKENS)).astype(int)
    hint = latent + rng.normal(0, mix.hint_noise, n)  # observable, noisy view of `latent`
    if burst:
        gaps = []
        t = 0.0
        while len(gaps) < n:
            r = rate * (2.0 if int(t // 60) % 2 == 0 else 0.5) * (2 / 2.5)  # mean rate = rate
            g = rng.exponential(1 / r)
            t += g
            gaps.append(g)
        arrival = np.cumsum(gaps[:n])
    else:
        arrival = np.cumsum(rng.exponential(1 / rate, n))
    return {"arrival": arrival, "prompt": prompt, "output": output, "task": task, "max_tokens": max_tok, "hint": hint}


def features(req):
    onehot = np.eye(len(NAMES))[req["task"]]
    return np.column_stack([onehot, np.log(req["prompt"]), np.log(req["max_tokens"]), req["hint"]])
