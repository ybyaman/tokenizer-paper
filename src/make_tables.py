"""LaTeX tables generated directly from results/*.csv (no hand-copied numbers)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CATEGORY, DATASETS, ROOT  # noqa: E402

RES = ROOT / "results"
TAB = ROOT / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
PROSE = "WikiText (prose)"


def tab_tokenizers():
    r = pd.read_csv(RES / "rq1_efficiency.csv")
    L = r[r.dataset != PROSE]
    W = r[r.dataset == PROSE].set_index("tokenizer")
    tot = L.groupby("tokenizer")[["tokens", "chars"]].sum()
    unk = L.groupby("tokenizer").apply(lambda g: (g.unk_rate * g.tokens).sum() / g.tokens.sum())
    a = pd.read_csv(RES / "rq2_attribution.csv")
    var = ["timestamp", "network", "path", "identifier", "number"]
    vshare = a[a["class"].isin(var)].groupby("tokenizer").tokens.sum() / a.groupby("tokenizer").tokens.sum()
    rows = []
    for t in W.index:
        cpt_log = tot.loc[t, "chars"] / tot.loc[t, "tokens"]
        rows.append((t, W.loc[t, "algorithm"], W.loc[t, "vocab"], W.loc[t, "chars_per_token"], cpt_log,
                     W.loc[t, "chars_per_token"] / cpt_log, tot.loc[t, "tokens"] / tot.loc["GPT-4o (o200k)", "tokens"],
                     vshare[t], unk[t]))
    rows.sort(key=lambda x: -x[4])
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Tokenizer & Algorithm & $|V|$ & \multicolumn{2}{c}{chars/token} & Log & Tokens & Var.\ & UNK \\",
             r" & & & prose & logs & penalty & vs.\ o200k & share & rate \\", r"\midrule"]
    for t, alg, v, cp, cl, pen, rel, vs, u in rows:
        lines.append(f"{t} & {alg} & {v/1000:.0f}k & {cp:.2f} & {cl:.2f} & {pen:.2f}$\\times$ & "
                     f"{rel:.2f} & {vs*100:.0f}\\% & {u*100:.2f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_tokenizers.tex").write_text("\n".join(lines) + "\n")


def tab_datasets():
    r = pd.read_csv(RES / "rq1_efficiency.csv")
    q = pd.read_csv(RES / "rq3_preprocessing.csv")
    ag = pd.read_csv(RES / "mask_agreement.csv", index_col=0).iloc[:, 0]
    show = ["GPT-4o (o200k)", "Qwen 2.5", "BERT (uncased)"]
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{tokens / line} & Penalty & Header & Masking & Template \\",
             r"System & Type & o200k & Qwen2.5 & BERT & (o200k) & share & saving & agreement \\", r"\midrule"]
    for d in sorted(DATASETS, key=lambda x: (CATEGORY[x], x)):
        x = r[r.dataset == d].set_index("tokenizer")
        sv = q[(q.dataset == d) & (q.tokenizer == "GPT-4o (o200k)") & (q.level == "L2 regex-masked message")].saving_vs_raw.iloc[0]
        lines.append(f"{d} & {CATEGORY[d]} & " + " & ".join(f"{x.loc[t,'tokens_per_line']:.1f}" for t in show) +
                     f" & {x.loc['GPT-4o (o200k)','penalty_vs_prose']:.2f}$\\times$"
                     f" & {x.loc['GPT-4o (o200k)','header_token_share']*100:.0f}\\%"
                     f" & {sv*100:.0f}\\% & {ag[d]*100:.0f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_datasets.tex").write_text("\n".join(lines) + "\n")


def tab_preprocessing():
    q = pd.read_csv(RES / "rq3_preprocessing.csv")
    s = q.groupby(["tokenizer", "level"]).tokens.sum().unstack() / (2000 * 16)
    cols = ["L0 raw line", "L1 message only", "L2 regex-masked message", "L3 oracle template",
            "L4 template dedup (W=100)", "L4' masked dedup (W=100)"]
    s = s[cols].sort_values("L0 raw line")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Tokenizer & Raw & Message & Masked & Oracle & \multicolumn{2}{c}{Window dedup ($W{=}100$)} \\",
             r" & line & only & message & template & oracle & masked \\", r"\midrule"]
    for t, row in s.iterrows():
        raw = row[cols[0]]
        cells = [f"{raw:.1f}"] + [f"{row[c]:.1f} ({(1-row[c]/raw)*100:.0f}\\%)" for c in cols[1:]]
        lines.append(f"{t} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_preprocessing.tex").write_text("\n".join(lines) + "\n")


def tab_downstream():
    p = RES / "rq4_downstream_bgl.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Input & Tokenizer & Tokens/line & Precision & Recall & F1 & F1 (unseen) \\", r"\midrule"]
    prev = None
    for _, x in d.iterrows():
        if prev is not None and x["input"] != prev:
            lines.append(r"\midrule")
        prev = x["input"]
        lines.append(f"{x['input']} & {x['tokenizer']} & {x['tokens_per_line']:.1f} & {x['precision']:.3f} & "
                     f"{x['recall']:.3f} & {x['f1']:.3f} & {x['f1_unseen']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_downstream.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    tab_tokenizers()
    tab_datasets()
    tab_preprocessing()
    tab_downstream()
    print("tables written to", TAB)
