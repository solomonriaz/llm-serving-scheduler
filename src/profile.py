"""Measure real GPT-2 latencies on this machine and fit a cost model.

Two operations matter to a serving scheduler:
- prefill: run the prompt through the model, build its KV cache;
- decode step: one new token for every sequence in the batch, reading
  the KV cache (padded to the longest sequence in the batch, as Hugging
  Face's dense caches are).

Timings use torch.mps.synchronize() around each call, after warm-up, and
take the median of repeats. Model: gpt2-medium (355M parameters), loaded
from Hugging Face (about 1.5 GB, downloaded and cached on first use).
"""
import itertools
import time

import numpy as np
import torch

from transformers import AutoModelForCausalLM  # noqa: E402

MODEL = "gpt2-medium"


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def free(dev):
    """Return cached GPU memory to the system. On a 16 GB unified-memory
    machine, the allocator's cache from large batches otherwise pushes later
    measurements into swap."""
    import gc
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()


def load(dev):
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(dev).eval()
    return m


@torch.inference_mode()
def time_prefill(model, dev, batch, length, repeats=5):
    ids = torch.randint(0, 50000, (batch, length), device=dev)
    out = []
    for i in range(repeats + 2):
        sync(dev)
        t0 = time.perf_counter()
        model(ids, use_cache=True)
        sync(dev)
        if i >= 2:
            out.append(time.perf_counter() - t0)
    return float(np.median(out))


@torch.inference_mode()
def time_decode(model, dev, batch, context, steps=8):
    ids = torch.randint(0, 50000, (batch, context), device=dev)
    past = model(ids, use_cache=True).past_key_values
    tok = torch.randint(0, 50000, (batch, 1), device=dev)
    out = []
    for i in range(steps + 2):
        sync(dev)
        t0 = time.perf_counter()
        r = model(tok, past_key_values=past, use_cache=True)
        sync(dev)
        past = r.past_key_values
        if i >= 2:
            out.append(time.perf_counter() - t0)
    return float(np.median(out))


def profile(model, dev, batches=(1, 2, 4, 8, 16, 32), lengths=(32, 128, 256, 512, 768)):
    time_decode(model, dev, 4, 64)  # warm-up kernels
    rows = []
    for b, L in itertools.product(batches, lengths):
        rows.append({"op": "decode", "batch": b, "tokens": L, "seconds": time_decode(model, dev, b, L)})
        rows.append({"op": "prefill", "batch": b, "tokens": L, "seconds": time_prefill(model, dev, b, L)})
        free(dev)
        print(rows[-2], rows[-1], flush=True)
    return {"device": str(dev), "model": MODEL, "torch": torch.__version__, "rows": rows}


def design(op, batch, tokens):
    """Features of the cost model (linear in its parameters)."""
    b, L = np.asarray(batch, float), np.asarray(tokens, float)
    if op == "decode":
        # fixed launch cost + per-sequence weights/IO + attention over the padded cache
        return np.stack([np.ones_like(b), b, b * L], -1)
    return np.stack([np.ones_like(b), b * L, b * L * L], -1)  # prefill: tokens + quadratic attention


def fit(rows, op):
    r = [x for x in rows if x["op"] == op]
    X = design(op, [x["batch"] for x in r], [x["tokens"] for x in r])
    y = np.array([x["seconds"] for x in r])
    # Fit relative error (weights 1/y) so small batches are not ignored; non-negative.
    from scipy.optimize import nnls
    coef, _ = nnls(X / y[:, None], np.ones_like(y))
    return coef


def predict(coef, op, batch, tokens):
    return design(op, batch, tokens) @ coef
