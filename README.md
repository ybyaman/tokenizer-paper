# Logs Are Not Prose: LLM Tokenizer Efficiency on System Logs

Code, results and paper for an empirical study of how 11 tokenizers (GPT-4o, GPT-4, Llama 3,
Qwen 2.5, DeepSeek-V3, Phi-4, Mistral, Gemma 2, BERT, RoBERTa, T5) encode system logs.

## Reproduce

```bash
pip install -r requirements.txt
python src/run_experiments.py      # RQ1-RQ3  -> results/rq1_*, rq2_*, rq3_*
python src/run_domain_bpe.py       # RQ3b     -> results/rq3b_domain_bpe.csv
python src/run_downstream.py       # RQ4      -> results/rq4_downstream_bgl.csv (needs data/full/BGL.log)
python src/make_figures.py && python src/make_tables.py
cd paper && latexmk -pdf main.tex
```

Data:
- `data/loghub/`: 2k-line Loghub samples with ground-truth templates (github.com/logpai/loghub)
- `data/nl/wikitext2_test.parquet`: WikiText-2 test split (Salesforce/wikitext on Hugging Face)
- `data/full/BGL.log`: full BGL from Loghub on Zenodo (record 8196385), not committed

## Layout
- `src/zoo.py`: tokenizer wrappers; `src/lexical.py`: lexical classes and regex masking
- `src/data.py`: loaders; `src/run_*.py`: experiments; `src/make_*.py`: figures and tables
- `results/`: all CSV outputs; `paper/`: LaTeX source, figures and tables
