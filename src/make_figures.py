"""Paper figures (PDF + PNG) from results/*.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# validated reference palette, categorical slots 1-3 (all-pairs safe)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

GROUP = {  # tokenizer -> (group label, colour, marker)
    "GPT-4o (o200k)": "digit-grouping LLM", "GPT-4 (cl100k)": "digit-grouping LLM",
    "Llama 3": "digit-grouping LLM", "Phi-4": "digit-grouping LLM", "DeepSeek-V3": "digit-grouping LLM",
    "Qwen 2.5": "digit-splitting LLM", "Gemma 2": "digit-splitting LLM", "Mistral v0.3": "digit-splitting LLM",
    "BERT (uncased)": "encoder-era", "RoBERTa": "encoder-era", "T5": "encoder-era",
}
GCOL = {"digit-grouping LLM": BLUE, "digit-splitting LLM": ORANGE, "encoder-era": AQUA}
GMARK = {"digit-grouping LLM": "o", "digit-splitting LLM": "s", "encoder-era": "^"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_prose_vs_logs():
    r = pd.read_csv(RES / "rq1_efficiency.csv")
    prose = r[r.dataset == "WikiText (prose)"].set_index("tokenizer").chars_per_token
    logs = r[r.dataset != "WikiText (prose)"].groupby("tokenizer").apply(
        lambda g: g.chars.sum() / g.tokens.sum())
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    offsets = {"GPT-4 (cl100k)": (6, -9), "Phi-4": (6, -17), "Llama 3": (-7, -7), "GPT-4o (o200k)": (6, 7),
               "DeepSeek-V3": (6, -3), "Qwen 2.5": (-6, 5), "Gemma 2": (6, -2), "Mistral v0.3": (6, -3),
               "BERT (uncased)": (-6, 6), "RoBERTa": (6, -3), "T5": (6, -3)}
    for t in prose.index:
        g = GROUP[t]
        ax.scatter(prose[t], logs[t], s=34, color=GCOL[g], marker=GMARK[g], edgecolor="white", linewidth=1, zorder=3)
        dx, dy = offsets.get(t, (6, 0))
        lab = "Llama 3 / cl100k / Phi-4" if t == "Llama 3" else t
        if t in ("GPT-4 (cl100k)", "Phi-4"):
            continue
        ax.annotate(lab, (prose[t], logs[t]), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    color=INK, ha="right" if dx < 0 else "left", va="center")
    ax.set_xlabel("characters per token, English prose (WikiText)")
    ax.set_ylabel("characters per token, system logs (Loghub)")
    ax.set_xlim(3.9, 4.8)
    ax.set_ylim(1.6, 2.75)
    for g, c in GCOL.items():
        ax.scatter([], [], color=c, marker=GMARK[g], label=g, s=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=6.3, handletextpad=0.2, columnspacing=0.8)
    save(fig, "fig1_prose_vs_logs")


def fig_class_cost():
    a = pd.read_csv(RES / "rq2_attribution.csv")
    r = pd.read_csv(RES / "rq1_efficiency.csv")
    m = a.merge(r[["tokenizer", "dataset", "chars"]], on=["tokenizer", "dataset"])
    m["cc"] = m.char_share * m.chars
    p = m.groupby(["tokenizer", "class"]).apply(lambda x: x.cc.sum() / x.tokens.sum()).unstack()
    classes = ["timestamp", "number", "network", "identifier", "path", "punct", "word"]
    show = [("GPT-4o (o200k)", BLUE), ("Qwen 2.5", ORANGE), ("BERT (uncased)", AQUA)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(classes))
    w = 0.26
    for i, (t, c) in enumerate(show):
        ax.bar(x + (i - 1) * w, p.loc[t, classes], width=w - 0.03, color=c, label=t, linewidth=0)
    ax.set_xticks(x, classes, rotation=30, ha="right", rotation_mode="anchor", fontsize=6.8)
    ax.set_ylabel("characters per token")
    ax.legend(fontsize=6.5, loc="upper left", ncol=1)
    ax.grid(axis="x", visible=False)
    save(fig, "fig2_class_cost")


def fig_preprocessing():
    q = pd.read_csv(RES / "rq3_preprocessing.csv")
    levels = ["L0 raw line", "L1 message only", "L2 regex-masked message", "L3 oracle template",
              "L4' masked dedup (W=100)"]
    names = ["raw\nline", "message\nonly", "regex-\nmasked", "oracle\ntemplate", "masked +\ndedup"]
    show = [("GPT-4o (o200k)", BLUE, "o"), ("Qwen 2.5", ORANGE, "s"), ("BERT (uncased)", AQUA, "^")]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for t, c, mk in show:
        s = q[q.tokenizer == t].groupby("level").tokens.sum() / q[q.tokenizer == t].groupby("level").tokens.count()
        y = [s[l] / 2000 for l in levels]
        ax.plot(range(len(levels)), y, color=c, marker=mk, lw=2, ms=5, label=t,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(range(len(levels)), names, fontsize=6.8)
    ax.set_ylabel("tokens per log line (mean of 16 systems)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=6.5)
    save(fig, "fig3_preprocessing")


def fig_domain_bpe():
    d = pd.read_csv(RES / "rq3b_domain_bpe.csv")
    order = ["LOO-log BPE 4k", "LOO-log BPE 16k", "LOO-log BPE 16k no-split", "Qwen 2.5", "BERT (uncased)",
             "GPT-4o (o200k)", "in-domain BPE 4k", "in-domain BPE 1k no-split", "in-domain BPE 4k no-split"]
    short = ["LOO-log 4k", "LOO-log 16k", "LOO-log 16k, no-split", "Qwen 2.5", "BERT", "GPT-4o",
             "in-domain \u22644k", "in-domain 1k, no-split", "in-domain \u22644k, no-split"]
    col = {"LOO-log BPE": ORANGE, "general LLM": BLUE, "in-domain BPE": AQUA}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, t in enumerate(order):
        s = d[d.tokenizer == t]
        c = col[s.kind.iloc[0]]
        ns = t.endswith("no-split")
        ax.scatter(np.full(len(s), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(s)),
                   s.chars_per_token, s=10, linewidth=0.9 if ns else 0, alpha=0.8 if ns else 0.45,
                   facecolor="white" if ns else c, edgecolor=c)
        ax.plot([i - 0.3, i + 0.3], [s.chars_per_token.median()] * 2, color=INK, lw=2)
    ax.set_yscale("log")
    ax.set_yticks([1.5, 2, 3, 5, 10, 20], ["1.5", "2", "3", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xticks(range(len(order)), short, rotation=35, ha="right", rotation_mode="anchor", fontsize=6.3)
    ax.set_ylabel("characters per token (held-out lines, log scale)")
    for k, c in col.items():
        ax.scatter([], [], color=c, label=k, s=12)
    ax.scatter([], [], facecolor="white", edgecolor=INK2, label="no-split pre-tokenisation", s=12, linewidth=0.9)
    ax.legend(fontsize=6, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_domain_bpe")

if __name__ == "__main__":
    fig_prose_vs_logs()
    fig_class_cost()
    fig_preprocessing()
    fig_domain_bpe()
    print("figures written to", FIG)
