"""Unified wrapper around the tokenizers studied in the paper.

Every tokenizer exposes:
  encode(text)          -> list[int] token ids (no special tokens)
  encode_offsets(text)  -> (ids, list[(start, end)]) character spans per token
  unk_id                -> id of the unknown token, or None for byte-level BPE
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# name -> (backend, identifier, family, algorithm)
TOKENIZERS = {
    "GPT-4o (o200k)":   ("tiktoken", "o200k_base", "OpenAI", "byte-level BPE"),
    "GPT-4 (cl100k)":   ("tiktoken", "cl100k_base", "OpenAI", "byte-level BPE"),
    "Llama 3":          ("hf", "unsloth/Llama-3.2-1B", "Meta", "byte-level BPE"),
    "Qwen 2.5":         ("hf", "Qwen/Qwen2.5-0.5B", "Alibaba", "byte-level BPE"),
    "DeepSeek-V3":      ("hf", "deepseek-ai/DeepSeek-V3", "DeepSeek", "byte-level BPE"),
    "Phi-4":            ("hf", "microsoft/phi-4", "Microsoft", "byte-level BPE"),
    "Mistral v0.3":     ("hf", "unsloth/mistral-7b-v0.3", "Mistral", "SentencePiece BPE"),
    "Gemma 2":          ("hf", "unsloth/gemma-2-2b", "Google", "SentencePiece BPE"),
    "RoBERTa":          ("hf", "FacebookAI/roberta-base", "Meta", "byte-level BPE"),
    "BERT (uncased)":   ("hf", "google-bert/bert-base-uncased", "Google", "WordPiece"),
    "T5":               ("hf", "google-t5/t5-base", "Google", "SentencePiece Unigram"),
}


@dataclass
class Tok:
    name: str
    backend: str
    ident: str
    family: str
    algorithm: str
    _impl: object = field(default=None, repr=False)
    unk_id: int | None = None
    vocab_size: int = 0

    def load(self) -> "Tok":
        if self.backend == "tiktoken":
            import tiktoken
            self._impl = tiktoken.get_encoding(self.ident)
            self.vocab_size = self._impl.n_vocab
            self.unk_id = None
        elif self.backend == "hf":
            from transformers import AutoTokenizer
            t = AutoTokenizer.from_pretrained(self.ident)
            assert t.is_fast, f"{self.ident} has no fast tokenizer (offsets needed)"
            self._impl = t
            self.vocab_size = len(t)
            self.unk_id = t.unk_token_id
        elif self.backend == "local":  # tokenizers.Tokenizer trained in this study
            self.vocab_size = self._impl.get_vocab_size()
            self.unk_id = None
        return self

    def encode(self, text: str) -> list[int]:
        if self.backend == "tiktoken":
            return self._impl.encode(text, disallowed_special=())
        if self.backend == "local":
            return self._impl.encode(text).ids
        return self._impl(text, add_special_tokens=False)["input_ids"]

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if self.backend == "tiktoken":
            return self._impl.encode_ordinary_batch(texts)
        if self.backend == "local":
            return [e.ids for e in self._impl.encode_batch(texts)]
        return self._impl(texts, add_special_tokens=False)["input_ids"]

    def encode_offsets(self, text: str):
        if self.backend == "tiktoken":
            ids = self._impl.encode(text, disallowed_special=())
            _, starts = self._impl.decode_with_offsets(ids)
            ends = starts[1:] + [len(text)]
            return ids, list(zip(starts, ends))
        if self.backend == "local":
            e = self._impl.encode(text)
            return e.ids, e.offsets
        out = self._impl(text, add_special_tokens=False, return_offsets_mapping=True)
        return out["input_ids"], out["offset_mapping"]


def load_all(names=None) -> list[Tok]:
    out = []
    for name, (backend, ident, family, algo) in TOKENIZERS.items():
        if names and name not in names:
            continue
        out.append(Tok(name, backend, ident, family, algo).load())
    return out
