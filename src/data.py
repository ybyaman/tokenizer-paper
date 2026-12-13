"""Loading Loghub 2k samples and the WikiText natural-language reference."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGHUB = ROOT / "data" / "loghub"
NL = ROOT / "data" / "nl" / "wikitext2_test.parquet"

DATASETS = ["Android", "Apache", "BGL", "Hadoop", "HDFS", "HealthApp", "HPC", "Linux",
            "Mac", "OpenSSH", "OpenStack", "Proxifier", "Spark", "Thunderbird",
            "Windows", "Zookeeper"]

CATEGORY = {  # coarse system type, used for grouping in the paper
    "HDFS": "Distributed", "Hadoop": "Distributed", "Spark": "Distributed",
    "Zookeeper": "Distributed", "OpenStack": "Distributed",
    "BGL": "Supercomputer", "HPC": "Supercomputer", "Thunderbird": "Supercomputer",
    "Windows": "OS", "Linux": "OS", "Mac": "OS",
    "Android": "Mobile", "HealthApp": "Mobile",
    "Apache": "Server app", "OpenSSH": "Server app", "Proxifier": "Standalone",
}


def load_loghub(name: str) -> pd.DataFrame:
    """Return a frame with columns: raw (full line), content, template."""
    d = LOGHUB / name
    raw = (d / f"{name}_2k.log").read_text(encoding="utf-8", errors="replace").splitlines()
    st = pd.read_csv(d / f"{name}_2k.log_structured.csv", dtype=str, keep_default_na=False)
    raw = [r for r in raw if r.strip()]
    if len(raw) != len(st):
        raise ValueError(f"{name}: {len(raw)} raw lines vs {len(st)} structured rows")
    return pd.DataFrame({"raw": raw, "content": st["Content"].tolist(),
                         "template": st["EventTemplate"].tolist(),
                         "event_id": st["EventId"].tolist()})


_WT_FIX = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" , ", ", "), (" . ", ". "),
           (" ; ", "; "), (" : ", ": "), (" 's", "'s"), ("( ", "("), (" )", ")")]


def load_wikitext() -> list[str]:
    """Paragraph-level English prose from WikiText-2 (test), detokenised."""
    df = pd.read_parquet(NL)
    paras = []
    for t in df["text"]:
        t = t.strip()
        if not t or t.startswith("="):
            continue
        for a, b in _WT_FIX:
            t = t.replace(a, b)
        t = re.sub(r" ([.,;:!?])", r"\1", t)
        paras.append(t)
    return paras
