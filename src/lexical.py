"""Character-level lexical classes for log lines, and regex variable masking.

Each character of a line receives one class. Classes are assigned by ordered
regular expressions (earlier rules win), then remaining alphanumeric runs are
classified as number / identifier / word, and everything else is punctuation
or whitespace.  The same labelling drives (i) the attribution of token cost to
field types (RQ2) and (ii) the regex masking pre-processing condition (RQ3).
"""
from __future__ import annotations

import re

import numpy as np

CLASSES = ["timestamp", "network", "path", "identifier", "number", "word", "punct", "space"]
C = {c: i for i, c in enumerate(CLASSES)}
VARIABLE = {C["timestamp"], C["network"], C["path"], C["identifier"], C["number"]}

_MON = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_DAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"

RULES: list[tuple[str, re.Pattern]] = [(c, re.compile(p)) for c, p in [
    # --- timestamps & dates -------------------------------------------------
    ("timestamp", r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"),
    ("timestamp", r"\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+"),          # BGL
    ("timestamp", r"\d{8}-\d{1,2}:\d{1,2}:\d{1,2}:\d+"),                     # HealthApp
    ("timestamp", r"\d{4}[./-]\d{2}[./-]\d{2}(?:_\d{2}:\d{2}:\d{2})?"),
    ("timestamp", r"\d{2}[/-]\d{2}[/-]\d{2,4}"),
    ("timestamp", rf"\b{_DAY}\s+{_MON}\s+\d{{1,2}}\b"),
    ("timestamp", rf"\b{_MON}\s+\d{{1,2}}\b"),
    ("timestamp", r"(?<![\d.])\d{1,2}:\d{2}:\d{2}(?:[.,:]\d+)?(?![\d.])"),
    ("timestamp", r"(?<![\d.])1[0-9]{9}(?:\.\d+)?(?!\d)"),                  # epoch seconds
    ("timestamp", r"(?<=\[)\d{2}\.\d{2}(?= )"),                              # Proxifier [10.30 ...
    # --- network ----------------------------------------------------------------
    ("network", r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>]+"),
    ("network", r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\d.])"),
    ("network", r"(?<![0-9a-fA-F:])(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}(?::\d{1,5})?"),
    ("network", r"(?<![0-9a-fA-F:])(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}(?![0-9a-fA-F:])"),
    ("network", r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|org|net|edu|gov|hk|cn|io|de|uk|ru|jp|local)(?::\d{1,5})?\b"),
    # --- paths ------------------------------------------------------------------
    ("path", r"(?:[A-Za-z]:)?(?:[\\/][\w.$@~+-]+){2,}[\\/]?"),
    # --- identifiers --------------------------------------------------------------
    ("identifier", r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
    ("identifier", r"\b0x[0-9a-fA-F]+\b"),
    ("identifier", r"(?<![\w-])blk_-?\d+"),
    ("identifier", r"\b(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{6,}\b"),
]]

_ALNUM_RUN = re.compile(r"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*")
_NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*")


def label_chars(text: str) -> np.ndarray:
    """Return an int8 array with the lexical class of every character."""
    lab = np.full(len(text), -1, dtype=np.int8)
    for cls, rx in RULES:
        ci = C[cls]
        for m in rx.finditer(text):
            s, e = m.span()
            if e > s and (lab[s:e] == -1).all():
                lab[s:e] = ci
    for m in _ALNUM_RUN.finditer(text):
        s, e = m.span()
        if not (lab[s:e] == -1).all():
            # run partially covered by a rule: label the uncovered part on its own
            for ss, ee in _free_segments(lab, s, e):
                lab[ss:ee] = _classify_run(text[ss:ee])
            continue
        lab[s:e] = _classify_run(text[s:e])
    for i, ch in enumerate(text):
        if lab[i] == -1:
            lab[i] = C["space"] if ch.isspace() else (
                C["word"] if ch.isalpha() else C["number"] if ch.isdigit() else C["punct"])
    return lab


def _free_segments(lab, s, e):
    i = s
    while i < e:
        if lab[i] == -1:
            j = i
            while j < e and lab[j] == -1:
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def _classify_run(run: str) -> int:
    if _NUMBER.fullmatch(run):
        return C["number"]
    has_d = any(ch.isdigit() for ch in run)
    has_a = any(ch.isalpha() for ch in run)
    if has_d and has_a:
        return C["identifier"]
    if has_d:
        return C["number"]  # e.g. 12-34
    return C["word"]


def mask(text: str, placeholder: str = "<*>") -> str:
    """Replace every maximal span of variable-class characters by a placeholder."""
    lab = label_chars(text)
    out, i, n = [], 0, len(text)
    while i < n:
        if lab[i] in VARIABLE:
            j = i
            while j < n and lab[j] in VARIABLE:
                j += 1
            out.append(placeholder)
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


_WS = re.compile(r"\s+")
_STAR_RUN = re.compile(r"(?:<\*>[\s,:;=_-]*)+<\*>")


def normalise_template(t: str) -> str:
    """Canonical form used to compare masked lines with ground-truth templates."""
    t = _STAR_RUN.sub("<*>", t)
    t = re.sub(r"\w*<\*>\w*", "<*>", t)   # blk_<*>, <*>ms -> <*>
    return _WS.sub(" ", t).strip()
