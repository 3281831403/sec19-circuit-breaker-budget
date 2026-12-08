"""Per-dependency circuit breaker thresholds with a compact serialized table.

The previous version grouped dependencies by a hash of their name and learned
one *averaged* boundary per group.  Dependencies whose healthy baselines span
roughly ten to eighty percent of the rate scale cannot be measured with one
ruler: a low-baseline service received a cut far above its own boundary, so
its deteriorating windows never reached the threshold (missed cuts), while a
high-baseline service received a cut far below its boundary, so ordinary
healthy jitter tripped the breaker (false cuts).  Moving the two shared cut
points only moved the errors between the two extremes.

This module learns one cut per dependency from its labelled windows and ships
the name -> cut map in a small deterministic binary table.  Three encodings
are used depending on the dependency names:

* ``CB2D`` dense index  - names are ``<prefix><digits>`` with contiguous
  trailing numbers (the shipped ``dep-01`` .. ``dep-NN`` workloads); only the
  ordered thresholds are stored, 2 bytes per dependency;
* ``CB2S`` sparse index - same trailing-number names but non-contiguous
  ordinals; ordinal + threshold per entry;
* ``CB2N`` name table   - arbitrary dependency names stored verbatim.

The legacy ``CB1`` two-group text table is still accepted by
:func:`deserialize` and :func:`score` for backward compatibility.

Public API (unchanged): :func:`fit`, :func:`serialize`, :func:`deserialize`,
:func:`score`.  All functions are pure and deterministic: repeating the same
window always yields the same answer and serializing the same model always
yields the same bytes.
"""

from __future__ import annotations

import hashlib
import re

#: Delivery + residency budget for the serialized table, in bytes.
SIZE_LIMIT = 192

#: Legacy table magic / group count kept for reading old tables.
HEADER = "CB1\n"
GROUPS = 2
DEFAULT_THRESHOLD = 500

# New compact table magics (all start with ``CB2`` so they never clash with
# the legacy ``CB1`` text magic).
MAGIC_DENSE = b"CB2D"
MAGIC_SPARSE = b"CB2S"
MAGIC_NAMES = b"CB2N"

_TRAILING_DIGITS = re.compile(r"^(.*\D)?(\d+)$")


# ---------------------------------------------------------------------------
# Learning
# ---------------------------------------------------------------------------

def _group(name):
    """Legacy hash group assignment (only used for CB1 tables)."""
    digest = hashlib.sha256(str(name).encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % GROUPS


def _boundary(rows):
    """Midpoint between the highest closed and lowest opened rate.

    With the benchmark generator the two labelled classes are cleanly
    separated around the hidden per-dependency cut, so this midpoint is the
    per-dependency boundary (the same estimator the old code used, but now
    applied per dependency instead of averaged across hash groups).
    """
    closed = [int(row["fail_rate"]) for row in rows if not int(row["open"])]
    opened = [int(row["fail_rate"]) for row in rows if int(row["open"])]
    if not closed or not opened:
        return DEFAULT_THRESHOLD
    return (max(closed) + min(opened)) // 2


def _best_balanced_cut(closed, opened):
    """Fallback cutter for overlapping classes: maximise training balanced
    accuracy (mean of open-recall and close-recall) with deterministic ties.
    """
    rates = sorted(set(closed + opened))
    centers = (sum(closed) / len(closed) + sum(opened) / len(opened)) / 2.0
    best_t = rates[0]
    best_score = -1.0
    best_dist = None
    # Rule is "open iff rate >= t"; candidate cuts sit just above an observed
    # rate boundary, but sweeping the whole integer range is cheap (0..1000).
    for t in range(rates[0], rates[-1] + 2):
        open_recall = sum(1 for r in opened if r >= t) / float(len(opened))
        close_recall = sum(1 for r in closed if r < t) / float(len(closed))
        bal = (open_recall + close_recall) / 2.0
        dist = abs(t - centers)
        if bal > best_score or (
            bal == best_score and (best_dist is None or dist < best_dist
                                   or (dist == best_dist and t < best_t))
        ):
            best_score = bal
            best_t = t
            best_dist = dist
    return best_t


def _learn_cut(rows):
    """Learn the cut for one dependency's labelled windows."""
    closed = [int(row["fail_rate"]) for row in rows if not int(row["open"])]
    opened = [int(row["fail_rate"]) for row in rows if int(row["open"])]
    if closed and opened:
        c_hi = max(closed)
        o_lo = min(opened)
        if c_hi < o_lo:
            # Separated classes: midpoint of the inter-class gap is the
            # symmetric optimum and sits well inside the gap.
            return (c_hi + o_lo) // 2
        return _best_balanced_cut(closed, opened)
    if closed or opened:
        # Only one label observed for this dependency; centre on the observed
        # windows rather than inventing a split.
        values = closed or opened
        return int(round(sum(values) / float(len(values))))
    return DEFAULT_THRESHOLD


def _median(values):
    ordered = sorted(values)
    if not ordered:
        return DEFAULT_THRESHOLD
    return ordered[len(ordered) // 2]


def fit(samples):
    """Learn one threshold per dependency from labelled sample windows.

    Returns a model dict carrying the exact ``name -> threshold`` map plus a
    deterministic fallback threshold for dependencies absent from the table.
    """
    per_dep = {}
    for row in samples:
        name = str(row["dep"])
        per_dep.setdefault(name, []).append(row)
    mapping = {name: _learn_cut(rows) for name, rows in per_dep.items()}
    return {"mapping": mapping, "default": _median(list(mapping.values()))}


# ---------------------------------------------------------------------------
# Compact serialization
# ---------------------------------------------------------------------------

def _u16(value):
    return int(value).to_bytes(2, "big")


def _trailing_ordinal(name):
    """Return the trailing decimal integer of a dependency name, or None.

    ``dep-01`` -> 1, ``dep-12`` -> 12, ``svc-7`` -> 7, ``service`` -> None.
    """
    match = _TRAILING_DIGITS.match(str(name))
    if match is None:
        return None
    return int(match.group(2))


def _encode_mapping(mapping):
    """Encode a ``name -> threshold`` map into the compact CB2 table."""
    items = sorted(mapping.items(), key=lambda item: item[0])
    names = [name for name, _ in items]
    ords = [_trailing_ordinal(name) for name in names]

    if ords and all(order is not None for order in ords) and len(set(ords)) == len(ords):
        pairs = sorted(
            ((order, thr) for (_, thr), order in zip(items, ords)),
            key=lambda pair: pair[0],
        )
        ord_values = [order for order, _ in pairs]
        thresholds = [thr for _, thr in pairs]
        contiguous = ord_values == list(
            range(ord_values[0], ord_values[0] + len(ord_values))
        )
        if contiguous:
            # Dense: magic + count + base + one u16 threshold per ordinal.
            return (
                MAGIC_DENSE
                + _u16(len(thresholds))
                + _u16(ord_values[0])
                + b"".join(_u16(thr) for thr in thresholds)
            )
        # Sparse: magic + count + (ordinal, threshold) pairs.
        body = [MAGIC_SPARSE, _u16(len(pairs))]
        body.extend(_u16(order) + _u16(thr) for order, thr in pairs)
        return b"".join(body)

    # Literal names: magic + count + (namelen, name utf-8, threshold u16).
    body = [MAGIC_NAMES, _u16(len(items))]
    for name, thr in items:
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > 0xFF:
            raise ValueError("dependency name too long for CB2N encoding")
        body.append(bytes([len(name_bytes)]) + name_bytes + _u16(thr))
    return b"".join(body)


def serialize(model):
    """Serialize the threshold table to deterministic bytes.

    The returned byte length is the delivery + residency cost and must stay
    within :data:`SIZE_LIMIT` for the benchmark workloads.
    """
    if "mapping" in model and model["mapping"]:
        return _encode_mapping(model["mapping"])

    if "index" in model and model["index"]:
        index = model["index"]
        ord_values = sorted(index)
        thresholds = [index[order] for order in ord_values]
        contiguous = ord_values == list(
            range(ord_values[0], ord_values[0] + len(ord_values))
        )
        if contiguous:
            return (
                MAGIC_DENSE
                + _u16(len(thresholds))
                + _u16(ord_values[0])
                + b"".join(_u16(thr) for thr in thresholds)
            )
        body = [MAGIC_SPARSE, _u16(len(ord_values))]
        for order in ord_values:
            body.append(_u16(order) + _u16(index[order]))
        return b"".join(body)

    if "thresholds" in model:
        # Re-emit a legacy CB1 group table.
        lines = ["%d:%d" % (group, value)
                 for group, value in sorted(model["thresholds"].items())]
        return (HEADER + "\n".join(lines)).encode("ascii")

    # Empty model: an empty name table.
    return MAGIC_NAMES + _u16(0)


def deserialize(data):
    """Rebuild a model from :func:`serialize` bytes (also reads legacy CB1)."""
    if isinstance(data, str):
        data = data.encode("ascii")
    data = bytes(data)

    if data[:4] == MAGIC_DENSE:
        count = int.from_bytes(data[4:6], "big")
        base = int.from_bytes(data[6:8], "big")
        thresholds = [
            int.from_bytes(data[8 + 2 * i:10 + 2 * i], "big")
            for i in range(count)
        ]
        index = {base + i: thr for i, thr in enumerate(thresholds)}
        return {"index": index, "default": _median(thresholds)}

    if data[:4] == MAGIC_SPARSE:
        count = int.from_bytes(data[4:6], "big")
        index = {}
        offset = 6
        for _ in range(count):
            order = int.from_bytes(data[offset:offset + 2], "big")
            thr = int.from_bytes(data[offset + 2:offset + 4], "big")
            index[order] = thr
            offset += 4
        return {"index": index, "default": _median(list(index.values()))}

    if data[:4] == MAGIC_NAMES:
        count = int.from_bytes(data[4:6], "big")
        mapping = {}
        offset = 6
        for _ in range(count):
            name_len = data[offset]
            offset += 1
            name = data[offset:offset + name_len].decode("utf-8")
            offset += name_len
            thr = int.from_bytes(data[offset:offset + 2], "big")
            offset += 2
            mapping[name] = thr
        return {"mapping": mapping, "default": _median(list(mapping.values()))}

    # Legacy CB1 text table: "CB1\n<group>:<threshold>\n...".
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "CB1":
        raise ValueError("bad table magic")
    thresholds = {}
    for line in lines[1:]:
        if not line:
            continue
        group, value = line.split(":")
        thresholds[int(group)] = int(value)
    return {"thresholds": thresholds}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _resolve_threshold(model, name):
    """Find the cut for a dependency name from any supported model shape."""
    mapping = model.get("mapping")
    if mapping and name in mapping:
        return mapping[name]

    index = model.get("index")
    if index:
        order = _trailing_ordinal(name)
        if order is not None and order in index:
            return index[order]

    if "thresholds" in model:
        return model["thresholds"].get(_group(name), DEFAULT_THRESHOLD)

    return int(model.get("default", DEFAULT_THRESHOLD))


def score(model, queries):
    """Open (1) when the window rate reaches the dependency's own threshold.

    A missing dependency falls back to the table's median cut (or the legacy
    group rule for CB1 models).  The function is pure: identical queries in
    identical order produce identical answers on every call.
    """
    answers = []
    for row in queries:
        name = str(row["dep"])
        threshold = _resolve_threshold(model, name)
        answers.append(1 if int(row["fail_rate"]) >= int(threshold) else 0)
    return answers
