"""Public multi-objective checks for circuit breaker thresholds.

Every check asserts the balanced accuracy of the open and close decisions and
the serialized threshold table size together.  Recording every labelled window
is exact but far too large; one global threshold fits easily but opens the wrong
breakers for dependencies whose healthy baseline differs.  Both goals have to
hold in the same run.
"""

from __future__ import annotations

import random

from breakerpanel import deserialize, fit, score, serialize

QUALITY_MIN = 0.9
SIZE_MAX = 192
DEPS = 12


def make_workload(seed, gap=150, jitter=20, per_dep=14, q_per_dep=10):
    """Labelled windows around a hidden per dependency threshold."""
    rng = random.Random(seed)
    thresholds = {}
    samples = []
    queries = []
    truth = []
    for index in range(DEPS):
        name = "dep-%02d" % (index + 1)
        threshold = 150 + (index * 67 + seed * 13) % 651
        thresholds[name] = threshold
        for _ in range(per_dep):
            opened = rng.random() < 0.5
            base = threshold + gap if opened else threshold - gap
            rate = max(0, min(1000, base + rng.randint(-jitter, jitter)))
            samples.append({"dep": name, "fail_rate": rate, "open": 1 if opened else 0})
        for _ in range(q_per_dep):
            opened = rng.random() < 0.5
            base = threshold + gap if opened else threshold - gap
            rate = max(0, min(1000, base + rng.randint(-jitter, jitter)))
            queries.append({"dep": name, "fail_rate": rate})
            truth.append(1 if opened else 0)
    return {"samples": samples, "queries": queries, "truth": truth, "thresholds": thresholds}


def quality_of(preds, truth):
    """Balanced accuracy of the open and close decisions."""
    true_pos = sum(1 for pred, real in zip(preds, truth) if pred and real)
    false_neg = sum(1 for pred, real in zip(preds, truth) if not pred and real)
    true_neg = sum(1 for pred, real in zip(preds, truth) if not pred and not real)
    false_pos = sum(1 for pred, real in zip(preds, truth) if pred and not real)
    open_rate = true_pos / float(true_pos + false_neg) if true_pos + false_neg else 1.0
    close_rate = true_neg / float(true_neg + false_pos) if true_neg + false_pos else 1.0
    return (open_rate + close_rate) / 2.0


def build(seed, gap=150, jitter=20, per_dep=14, q_per_dep=10):
    workload = make_workload(seed, gap, jitter, per_dep, q_per_dep)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(value in (0, 1) for value in preds)
    assert score(deserialize(data), workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, gap=150, jitter=20, per_dep=14, q_per_dep=10):
    quality, size = build(seed, gap, jitter, per_dep, q_per_dep)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 41},
    "tight_gap": {"seed": 42, "gap": 120},
    "noisy": {"seed": 43, "jitter": 45},
    "many_windows": {"seed": 44, "per_dep": 20, "q_per_dep": 12},
    "wide_gap": {"seed": 45, "gap": 170},
}


def test_baseline_thresholds():
    assert_balanced(**CASES["baseline"])


def test_tight_gap():
    assert_balanced(**CASES["tight_gap"])


def test_noisy_windows():
    assert_balanced(**CASES["noisy"])


def test_many_windows():
    assert_balanced(**CASES["many_windows"])


def test_wide_gap():
    assert_balanced(**CASES["wide_gap"])