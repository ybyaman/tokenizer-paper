"""Run all tokenizer-efficiency experiments (RQ1-RQ3) and write CSVs to results/.

RQ1  How many tokens do off-the-shelf LLM tokenizers spend on log lines,
     compared with English prose?                      -> rq1_efficiency.csv
RQ2  Which lexical field types consume the tokens?    -> rq2_attribution.csv
RQ3  How much do standard pre-processing steps save?  -> rq3_preprocessing.csv
     (raw line, message only, regex-masked message, oracle template,
      template de-duplication within windows of W lines)
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import CATEGORY, DATASETS, ROOT, load_loghub, load_wikitext  # noqa: E402
from lexical import CLASSES, label_chars, mask, normalise_template  # noqa: E402
from zoo import load_all  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CONTEXT = 8192
WINDOW = 100


def ntok(tok, texts):
    return np.array([len(x) for x in tok.encode_batch(list(texts))])


def attribute(tok, text, lab):
    """Return Counter class->tokens for one line (majority class of non-space chars)."""
    ids, offs = tok.encode_offsets(text)
    cnt = Counter()
    for (s, e) in offs:
        if e <= s:
            e = min(s + 1, len(text))
        seg = lab[s:e]
        if len(seg) == 0:
            cnt["space"] += 1
            continue
        nonsp = seg[seg != CLASSES.index("space")]
        if len(nonsp) == 0:
            cnt["space"] += 1
        else:
            cnt[CLASSES[np.bincount(nonsp).argmax()]] += 1
    return cnt, ids, offs


def dedup_window(templates: list[str]) -> str:
    """Represent a window as its unique templates with occurrence counts, in order of first use."""
    c = Counter(templates)
    seen, rows = set(), []
    for t in templates:
        if t not in seen:
            seen.add(t)
            rows.append(f"{c[t]}x {t}")
    return "\n".join(rows)


def main():
    t0 = time.time()
    toks = load_all()
    print(f"loaded {len(toks)} tokenizers in {time.time()-t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- data
    data = {}
    for d in DATASETS:
        df = load_loghub(d)
        df["masked"] = [mask(c) for c in df["content"]]
        df["labels"] = [label_chars(r) for r in df["raw"]]
        df["content_start"] = [r.rfind(c.strip()) if c.strip() else len(r)
                               for r, c in zip(df["raw"], df["content"])]
        data[d] = df
    wiki = load_wikitext()
    wiki_chars = sum(len(p) for p in wiki)

    # template agreement of the regex masking (information-retention proxy)
    agree = {d: float(np.mean([normalise_template(m) == normalise_template(t)
                                for m, t in zip(df["masked"], df["template"])]))
             for d, df in data.items()}

    # character composition of raw lines
    comp_rows = []
    for d, df in data.items():
        allab = np.concatenate(df["labels"].tolist())
        bc = np.bincount(allab, minlength=len(CLASSES)) / len(allab)
        comp_rows.append({"dataset": d, **{c: bc[i] for i, c in enumerate(CLASSES)}})
    pd.DataFrame(comp_rows).to_csv(OUT / "char_composition.csv", index=False)

    rq1, rq2, rq3 = [], [], []
    for tok in toks:
        ts = time.time()
        # ------------------------------------------------ prose reference
        wiki_tok = int(ntok(tok, wiki).sum())
        wiki_cpt = wiki_chars / wiki_tok
        wiki_words = sum(len(p.split()) for p in wiki)
        rq1.append({"tokenizer": tok.name, "family": tok.family, "algorithm": tok.algorithm,
                    "vocab": tok.vocab_size, "dataset": "WikiText (prose)", "category": "Prose",
                    "lines": len(wiki), "chars": wiki_chars, "tokens": wiki_tok,
                    "chars_per_token": wiki_cpt, "tokens_per_word": wiki_tok / wiki_words,
                    "tokens_per_line": np.nan, "unk_rate": np.nan, "lines_in_context": np.nan,
                    "penalty_vs_prose": 1.0})
        for d, df in data.items():
            # ------------------------------------------------ RQ1 + RQ2 (raw lines)
            cls_tok = Counter()
            unk = 0
            header_tok = 0
            per_line = []
            for raw, lab, cs in zip(df["raw"], df["labels"], df["content_start"]):
                cnt, ids, offs = attribute(tok, raw, lab)
                cls_tok.update(cnt)
                per_line.append(len(ids))
                if tok.unk_id is not None:
                    unk += sum(1 for i in ids if i == tok.unk_id)
                header_tok += sum(1 for (s, e) in offs if (s + e) / 2 < cs)
            per_line = np.array(per_line)
            chars = int(sum(len(r) for r in df["raw"]))
            words = int(sum(len(r.split()) for r in df["raw"]))
            T = int(per_line.sum())
            cpt = chars / T
            rq1.append({"tokenizer": tok.name, "family": tok.family, "algorithm": tok.algorithm,
                        "vocab": tok.vocab_size, "dataset": d, "category": CATEGORY[d],
                        "lines": len(df), "chars": chars, "tokens": T,
                        "chars_per_token": cpt, "tokens_per_word": T / words,
                        "tokens_per_line": per_line.mean(),
                        "tokens_per_line_p95": np.percentile(per_line, 95),
                        "unk_rate": unk / T if tok.unk_id is not None else 0.0,
                        "lines_in_context": CONTEXT / per_line.mean(),
                        "penalty_vs_prose": wiki_cpt / cpt,
                        "header_token_share": header_tok / T})
            allab = np.concatenate(df["labels"].tolist())
            char_share = np.bincount(allab, minlength=len(CLASSES)) / len(allab)
            for i, c in enumerate(CLASSES):
                rq2.append({"tokenizer": tok.name, "dataset": d, "class": c,
                            "tokens": cls_tok[c], "token_share": cls_tok[c] / T,
                            "char_share": char_share[i],
                            "chars_per_token": (char_share[i] * chars / cls_tok[c]) if cls_tok[c] else np.nan})

            # ------------------------------------------------ RQ3 (pre-processing ladder)
            lv = {
                "L0 raw line": T,
                "L1 message only": int(ntok(tok, df["content"]).sum()),
                "L2 regex-masked message": int(ntok(tok, df["masked"]).sum()),
                "L3 oracle template": int(ntok(tok, df["template"]).sum()),
            }
            wins = [df["template"].tolist()[i:i + WINDOW] for i in range(0, len(df), WINDOW)]
            lv[f"L4 template dedup (W={WINDOW})"] = int(ntok(tok, [dedup_window(w) for w in wins]).sum())
            # same dedup but with the regex-masked messages (no oracle parser needed)
            mwins = [[normalise_template(m) for m in df["masked"].tolist()[i:i + WINDOW]]
                     for i in range(0, len(df), WINDOW)]
            lv[f"L4' masked dedup (W={WINDOW})"] = int(ntok(tok, [dedup_window(w) for w in mwins]).sum())
            for k, v in lv.items():
                rq3.append({"tokenizer": tok.name, "dataset": d, "level": k, "tokens": v,
                            "tokens_per_line": v / len(df), "saving_vs_raw": 1 - v / T,
                            "mask_template_agreement": agree[d]})
        print(f"{tok.name:18s} done in {time.time()-ts:5.1f}s", flush=True)

    pd.DataFrame(rq1).to_csv(OUT / "rq1_efficiency.csv", index=False)
    pd.DataFrame(rq2).to_csv(OUT / "rq2_attribution.csv", index=False)
    pd.DataFrame(rq3).to_csv(OUT / "rq3_preprocessing.csv", index=False)
    pd.Series(agree, name="mask_template_agreement").to_csv(OUT / "mask_agreement.csv")
    print(f"all done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
