"""Circuit breaker thresholds for downstream dependencies.

The client carries one small threshold table shared by groups of dependencies,
which keeps the table a fixed size however many services call through it.
"""

from __future__ import annotations

import hashlib

HEADER = "CB1\n"
GROUPS = 2


def _group(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % GROUPS


def _boundary(rows):
    closed = [int(row["fail_rate"]) for row in rows if not int(row["open"])]
    opened = [int(row["fail_rate"]) for row in rows if int(row["open"])]
    if not closed or not opened:
        return 500
    return (max(closed) + min(opened)) // 2


def fit(samples):
    """Learn one boundary per dependency group."""
    per_dep = {}
    for row in samples:
        per_dep.setdefault(str(row["dep"]), []).append(row)
    grouped = {}
    for name, rows in per_dep.items():
        grouped.setdefault(_group(name), []).append(_boundary(rows))
    thresholds = {}
    for group, values in grouped.items():
        thresholds[group] = int(round(sum(values) / float(len(values))))
    return {"thresholds": thresholds}


def score(model, queries):
    """Open when the window rate reaches the threshold of its group."""
    thresholds = model["thresholds"]
    answers = []
    for row in queries:
        threshold = thresholds.get(_group(str(row["dep"])), 500)
        answers.append(1 if int(row["fail_rate"]) >= threshold else 0)
    return answers


def serialize(model):
    """Encode one threshold per group; the length is the memory cost."""
    lines = ["%d:%d" % (group, value) for group, value in sorted(model["thresholds"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the thresholds from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "CB1":
        raise ValueError("bad magic")
    thresholds = {}
    for line in lines[1:]:
        if not line:
            continue
        group, value = line.split(":")
        thresholds[int(group)] = int(value)
    return {"thresholds": thresholds}