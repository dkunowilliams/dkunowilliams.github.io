"""Parse cyclic voltammetry text files from CH Instruments and BioLogic EC-Lab.

The format is detected automatically. Every file is returned in the same form:
potential in V and current in A, with the IUPAC sign (oxidation positive).
Runs in the browser via Pyodide.
"""
import json
import math
import re

NUMBER = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _number(text):
    match = re.search(NUMBER, text or "")
    return float(match.group()) if match else None


def _float(text):
    return float(text.strip().replace(",", ".")) if "," in text and "." not in text else float(text)


def _unit_factor(prefix):
    """Factor to convert a current unit such as mA, uA or A to amperes."""
    prefix = prefix.strip()
    if prefix.startswith("m"):
        return 1e-3
    if prefix.startswith("n"):
        return 1e-9
    if prefix.startswith("p"):
        return 1e-12
    if prefix == "":
        return 1.0
    return 1e-6  # u, µ, or a mis-decoded micro sign


def _split_segments(e):
    """Split where the scan direction reverses, ignoring small noise at the turning points."""
    low, high = min(e), max(e)
    steps = sorted(abs(e[k] - e[k - 1]) for k in range(1, len(e)) if e[k] != e[k - 1])
    median = steps[len(steps) // 2] if steps else 0.0
    threshold = max(0.02 * (high - low), min(3 * median, 0.1 * (high - low)))

    cuts, direction, extreme, extreme_at = [], 0, e[0], 0
    for k in range(1, len(e)):
        v = e[k]
        if direction == 0:
            if abs(v - e[0]) >= threshold:
                direction = 1 if v > e[0] else -1
                extreme, extreme_at = v, k
        elif (v - extreme) * direction > 0:
            extreme, extreme_at = v, k
        elif (extreme - v) * direction >= threshold:
            cuts.append(extreme_at + 1)
            direction = -direction
            tail = range(extreme_at + 1, k + 1)
            extreme_at = max(tail, key=lambda j: e[j] * direction)
            extreme = e[extreme_at]
    bounds = [0] + cuts + [len(e)]
    return [(bounds[n], bounds[n + 1]) for n in range(len(bounds) - 1) if bounds[n + 1] - bounds[n] > 1]


def _result(instrument, e, i, meta):
    if len(e) < 2:
        raise ValueError("No potential/current data found.")
    segments = _split_segments(e)
    meta = dict(meta, instrument=instrument)
    return json.dumps({"meta": meta, "segments": [{"e": e[a:b], "i": i[a:b]} for a, b in segments]})


def _ch(lines):
    meta, start = {}, None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"potential\s*/\s*v\s*,", stripped, re.I):
            start = index + 1
            break
        if "=" in stripped:
            key, _, value = stripped.partition("=")
            meta[key.strip()] = value.strip()
    if start is None:
        raise ValueError("Unrecognized file. Supported formats: CH Instruments and EC-Lab text exports.")
    e, i = [], []
    for line in lines[start:]:
        parts = [p for p in re.split(r"[,\s;]+", line.strip()) if p]
        if len(parts) < 2:
            continue
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if math.isfinite(a) and math.isfinite(b):
            e.append(a)
            i.append(-b)  # CH Instruments reports reduction as positive; IUPAC is the opposite
    expected = _number(meta.get("Segment", ""))
    return _result("CH Instruments", e, i, {
        "scan_rate": meta.get("Scan Rate (V/s)"),
        "expected_segments": int(expected) if expected else None,
    })


def _eclab(lines):
    header = None
    for index, line in enumerate(lines[:400]):
        if "\t" in line and re.search(r"(^|\t)\s*<?Ewe", line):
            header = index
            break
    if header is None:
        raise ValueError("EC-Lab file found, but no Ewe/V column.")
    names = [c.strip() for c in lines[header].split("\t")]

    def find(pattern):
        for position, name in enumerate(names):
            match = re.match(pattern, name)
            if match:
                return position, match
        return None, None

    ei, em = find(r"^<?Ewe>?\s*/\s*(m?)V$")
    ii, im = find(r"^<?I>?\s*/\s*(\S*?)A$")
    if ei is None or ii is None:
        raise ValueError("EC-Lab file needs Ewe/V and I/mA (or similar) columns.")
    e_factor = 1e-3 if em.group(1) == "m" else 1.0
    i_factor = _unit_factor(im.group(1))

    rate = None
    for line in lines[:header]:
        found = re.match(r"^dE/dt\s+(" + NUMBER + r")", line)
        if found:
            unit = next((l for l in lines[:header] if l.startswith("dE/dt unit")), "")
            rate = float(found.group(1)) * (1e-3 if "mV" in unit else 1.0)
            break

    e, i = [], []
    for line in lines[header + 1:]:
        parts = line.split("\t")
        if len(parts) <= max(ei, ii):
            continue
        try:
            a, b = _float(parts[ei]), _float(parts[ii])
        except ValueError:
            continue
        if math.isfinite(a) and math.isfinite(b):
            e.append(a * e_factor)
            i.append(b * i_factor)  # EC-Lab already uses oxidation positive
    return _result("EC-Lab", e, i, {"scan_rate": rate, "expected_segments": None})


def parse(text):
    lines = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[0].strip().upper().startswith("EC-LAB ASCII FILE"):
        return _eclab(lines)
    return _ch(lines)
