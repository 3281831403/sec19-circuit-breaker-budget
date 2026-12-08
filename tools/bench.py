"""Benchmark the current breaker thresholds at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from breakerpanel import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.9
SIZE_MAX = 192


def make_workload(scale):
    deps = 5 if scale == "small" else 12
    rng = random.Random(20261119)
    samples = []
    queries = []
    truth = []
    for index in range(deps):
        name = "dep-%02d" % (index + 1)
        threshold = 500 if scale == "small" else 150 + (index * 67) % 651
        for _ in range(14):
            opened = rng.random() < 0.5
            base = threshold + 150 if opened else threshold - 150
            rate = max(0, min(1000, base + rng.randint(-20, 20)))
            samples.append({"dep": name, "fail_rate": rate, "open": 1 if opened else 0})
        for _ in range(10):
            opened = rng.random() < 0.5
            base = threshold + 150 if opened else threshold - 150
            rate = max(0, min(1000, base + rng.randint(-20, 20)))
            queries.append({"dep": name, "fail_rate": rate})
            truth.append(1 if opened else 0)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    true_pos = sum(1 for pred, real in zip(preds, truth) if pred and real)
    false_neg = sum(1 for pred, real in zip(preds, truth) if not pred and real)
    true_neg = sum(1 for pred, real in zip(preds, truth) if not pred and not real)
    false_pos = sum(1 for pred, real in zip(preds, truth) if pred and not real)
    open_rate = true_pos / float(true_pos + false_neg) if true_pos + false_neg else 1.0
    close_rate = true_neg / float(true_neg + false_pos) if true_neg + false_pos else 1.0
    return (open_rate + close_rate) / 2.0


def main(argv=None):
    parser = argparse.ArgumentParser(description="breaker threshold benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s deps=%d queries=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len({row["dep"] for row in workload["samples"]}),
            len(workload["queries"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())