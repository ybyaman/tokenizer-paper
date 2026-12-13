"""RQ3b: do log-specific BPE tokenizers beat general LLM tokenizers?

For every target dataset D we evaluate on the last 1,000 lines of D and compare:
  * general LLM tokenizers (best = GPT-4o o200k, plus a digit-splitting one, Qwen 2.5)
  * LOO-log BPE   : byte-level BPE trained on all lines of the 15 *other* datasets
  * in-domain BPE : byte-level BPE trained on the first 1,000 lines of D
for vocabulary sizes 1k, 4k and 16k, each with two pre-tokenisation settings:
  * split    : standard byte-level pre-tokenisation (GPT-2 regex: splits on spaces/punctuation)
  * no-split : whole lines, no pre-tokenisation, so merges may cross spaces (as in ContraLog)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

sys.path.insert(0, str(Path(__file__).parent))
from data import DATASETS, ROOT, load_loghub  # noqa: E402
from zoo import load_all  # noqa: E402

OUT = ROOT / "results"
VOCABS = [1000, 4000, 16000]
SPLIT = 1000


def train_bpe(lines, vocab, split=True):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=split)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(lines, trainer=tr)
    return tok


def count(tok, lines):
    return int(sum(len(e.ids) for e in tok.encode_batch(lines)))


def main():
    raw = {d: load_loghub(d)["raw"].tolist() for d in DATASETS}
    general = load_all(["GPT-4o (o200k)", "Qwen 2.5", "BERT (uncased)"])
    rows = []
    for d in DATASETS:
        test = raw[d][SPLIT:]
        chars = sum(len(x) for x in test)
        for g in general:
            T = int(sum(len(x) for x in g.encode_batch(test)))
            rows.append({"dataset": d, "tokenizer": g.name, "kind": "general LLM",
                         "vocab": g.vocab_size, "tokens": T, "chars_per_token": chars / T})
        others = [x for o in DATASETS if o != d for x in raw[o]]
        for v in VOCABS:
            for kind, train in [("LOO-log BPE", others), ("in-domain BPE", raw[d][:SPLIT])]:
                for split in (True, False):
                    tok = train_bpe(train, v, split=split)
                    T = count(tok, test)
                    suffix = "" if split else " no-split"
                    rows.append({"dataset": d, "tokenizer": f"{kind} {v//1000}k{suffix}", "kind": kind,
                                 "pretok": "split" if split else "no-split",
                                 "vocab": tok.get_vocab_size(), "tokens": T, "chars_per_token": chars / T})
        print(d, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rq3b_domain_bpe.csv", index=False)


if __name__ == "__main__":
    main()
