"""RQ4: do tokenizer choice and token-saving pre-processing change what a
downstream anomaly detector can learn?

Probe: message-level anomaly detection on the full BGL log (4.7M lines, alert
labels from the first column).  For each (tokenizer, input form) we represent
a line as a bag of token ids (TF-IDF) and train a class-balanced logistic
regression on the chronologically first 80% of lines, testing on the last 20%.
The probe is deliberately simple: it measures how much anomaly-relevant signal
survives tokenisation and masking, not state-of-the-art accuracy.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT  # noqa: E402
from lexical import mask  # noqa: E402
from run_domain_bpe import train_bpe  # noqa: E402
from zoo import load_all  # noqa: E402

OUT = ROOT / "results"
BGL = ROOT / "data" / "full" / "BGL.log"
TRAIN_FRAC = 0.8
STRIDE = 10  # keep every 10th line (chronology preserved) to fit CPU/RAM budget


def load_bgl():
    labels, header, content = [], [], []
    with open(BGL, encoding="utf-8", errors="replace") as f:
        for k, line in enumerate(f):
            if k % STRIDE:
                continue
            p = line.rstrip("\n").split(" ", 9)
            labels.append(p[0] != "-")
            header.append(" ".join(p[1:9]))
            content.append(p[9] if len(p) > 9 else "")
    return np.array(labels), header, content


def bag(ids_list, n_features):
    indptr = np.zeros(len(ids_list) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(x) for x in ids_list])
    indices = np.fromiter((i for x in ids_list for i in x), dtype=np.int64, count=indptr[-1])
    data = np.ones(len(indices), dtype=np.float32)
    m = sparse.csr_matrix((data, indices, indptr), shape=(len(ids_list), n_features))
    m.sum_duplicates()
    return m


def main():
    t0 = time.time()
    y, header, content = load_bgl()
    n = len(y)
    cut = int(n * TRAIN_FRAC)
    print(f"BGL: {n} lines, {y.mean():.3%} anomalous; train {cut}, test {n-cut}", flush=True)

    forms = {"raw line": [h + " " + c for h, c in zip(header, content)],
             "message only": content}
    uniq_msg = sorted(set(content))
    mmap = {u: mask(u) for u in uniq_msg}
    forms["regex-masked message"] = [mmap[c] for c in content]
    print(f"masked {len(uniq_msg)} unique messages ({time.time()-t0:.0f}s)", flush=True)

    toks = load_all(["GPT-4o (o200k)", "Qwen 2.5", "BERT (uncased)", "T5"])
    rng = np.random.default_rng(0)
    bpe_train = [forms["raw line"][i] for i in rng.choice(cut, 100_000, replace=False)]
    bpe = train_bpe(bpe_train, 4000)

    rows = []
    for form, texts in forms.items():
        uniq, inv = np.unique(np.array(texts, dtype=object), return_inverse=True)
        uniq = uniq.tolist()
        enc = [(t.name, t.vocab_size, t.encode_batch) for t in toks]
        enc.append(("in-domain BPE 4k", bpe.get_vocab_size(),
                    lambda xs: [e.ids for e in bpe.encode_batch(xs)]))
        for name, V, f in enc:
            ts = time.time()
            ids = f(uniq)
            lens = np.array([len(x) for x in ids])
            X_u = bag(ids, V)
            # training rows: unique (text, label) pairs in the train split, weighted by count
            tr_key = pd.DataFrame({"u": inv[:cut], "y": y[:cut]}).value_counts().reset_index()
            Xtr = X_u[tr_key["u"].to_numpy()]
            tfidf = TfidfTransformer(sublinear_tf=True).fit(Xtr)
            clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", solver="liblinear")
            clf.fit(tfidf.transform(Xtr), tr_key["y"].to_numpy(), sample_weight=tr_key["count"].to_numpy())
            te_u = np.unique(inv[cut:])
            pred_u = np.zeros(len(uniq), dtype=bool)
            pred_u[te_u] = clf.predict(tfidf.transform(X_u[te_u]))
            pred = pred_u[inv[cut:]]
            p, r, f1, _ = precision_recall_fscore_support(y[cut:], pred, average="binary", zero_division=0)
            unseen = ~np.isin(inv[cut:], np.unique(inv[:cut]))
            pu, ru, fu, _ = precision_recall_fscore_support(y[cut:][unseen], pred[unseen], average="binary",
                                                           zero_division=0)
            rows.append({"input": form, "tokenizer": name, "tokens_per_line": lens[inv].mean(),
                         "unique_inputs": len(uniq), "precision": p, "recall": r, "f1": f1,
                         "test_unseen_share": unseen.mean(), "f1_unseen": fu,
                         "precision_unseen": pu, "recall_unseen": ru})
            print(f"{form:22s} {name:18s} tok/line={lens[inv].mean():6.1f} F1={f1:.4f} "
                  f"F1_unseen={fu:.4f} ({time.time()-ts:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rq4_downstream_bgl.csv", index=False)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
