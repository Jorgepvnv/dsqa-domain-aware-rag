# Domain-aware RAG for expert question answering (IEEE CIS 2026 DSQA Challenge)

Code for the system that ranked **3rd** in the
[IEEE CIS 2026 Technical Challenge on Domain-Specific Question Answering](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit)
(hidden benchmark: 66.25 in 2,649.6 s; public set: 71.43).

The task is to answer expert questions about the **IFMIF-DONES** fusion neutron source and about
specialised **AI research papers** with a fixed open-weight model (Olmo-3.1-32B-Instruct), offline, on
one H100 and within one hour. The model is not modified; the system adapts *what the model reads*.

The paper is in [`paper/main.tex`](paper/main.tex) (IEEE conference format; compile with pdfLaTeX or
upload the folder to Overleaf).

## The system in brief

| Stage | What it does |
|---|---|
| Ingestion | Docling (GPU, 22-min budget, PyMuPDF fallback) → cleaning (journal cover pages, references, repeated headers) → section-aware chunks of ≤512 tokens with a `title > section` prefix; tables in their own chunks |
| Indexing | bge-base-en-v1.5 dense embeddings + BM25; **table views**: a second embedding per table built from its caption and the sentences that cite it |
| Retrieval | weighted reciprocal rank fusion (k = 10, BM25 weight 0.25) |
| Reranking | **the generator itself**: P(yes) from the first-token logits of a relevance prompt, fused with the first-stage order |
| Routing | a question goes to IFMIF-DONES if it names the facility or most of its top-20 chunks come from facility documents |
| Context | **AI: focused**, the 2 best documents as contiguous spans (+ Olmo-generated keywords as an extra BM25 list, 30 candidates). **IFMIF-DONES: dispersed**, fragments from any document (table views, 50 candidates). Up to 10k tokens |
| Generation | greedy, domain-expert system prompt, adaptive clock that skips steps or shortens answers to stay within the hour |

The per-domain settings are in `DOMAIN_CFG` at the top of [`03_rag/main.py`](03_rag/main.py).

## Repository layout

```
03_rag/
  main.py            final submission (= submission 10), entry point answer(question, corpus_dir, model_id)
  build.sh           downloads Docling's layout model and bge-base-en-v1.5 and builds the Codabench zip
proxy_corpus/
  layer_a_manifest.csv, MANUAL_DOWNLOADS.md   list and sources of the 99 public PDFs of the proxy corpus
  analysis/          offline evaluation scripts (see below) and question sets; reports go to out/
sample/              sample questions and source sites from the official starter kit
paper/               methodology paper (LaTeX)
```

## Building a submission

```bash
pip install -r requirements-participant.txt
cd 03_rag && bash build.sh        # -> ../03_rag_submission.zip (~550 MB: main.py + models)
```

The evaluation environment has no internet access, so the layout model and the embedder travel in the
zip. The reranker and generator is the platform's own model (`model_id`).

## Offline evaluation

The PDFs of the proxy corpus are not redistributed. Download them into `proxy_corpus/pdfs/` using the
URLs in `layer_a_manifest.csv` and `MANUAL_DOWNLOADS.md`. Then:

| Script | Purpose |
|---|---|
| `01_extract.py` | Docling and PyMuPDF extraction of every PDF (cached) |
| `02_analyze.py`, `03_clean_eval.py` | corpus analysis, cleaning and chunking comparison |
| `05_rerank.py` | fusion weights and reranking of the first stage |
| `07_main_eval.py` | document-level retrieval (MRR, hit@k) of `03_rag/main.py` as is; `--pymupdf` for the PyMuPDF path |
| `08_fact_eval.py`, `15_fact_ctx.py` | **fact-in-context**: does the key fact reach the generator's context? |
| `09_table_views.py` | table-view experiment |
| `10_e2e_eval.py`, `13_judge.py`, `20_run_variant.sh` | end-to-end runs with a substitute generator through OpenRouter, and an LLM judge |
| `16_query_expand.py` | query expansion (keywords, HyDE); shared helpers for 17 and 21 |
| `17_doc_focus.py` | focused-context experiment (documents, windows, token budget) |
| `21_domain_route.py` | domain classification of documents and questions |

Question sets: `sample/sample_qa.json` (25 official samples), `eval_extended.json` (38 questions written
from the papers), `facts_dones.json` (40 synthetic IFMIF-DONES table questions), with key-fact patterns in
`fact_keys.json`.

Scripts 10 and 13 need an `OPENROUTER_API_KEY` environment variable. The `.sh` runners use `$PYTHON`
(default `python`).

## Acknowledgements

Starter kit, sample data and evaluation platform by the IEEE CIS Task Force on LLMs and CI for GPAIS.
An AI coding assistant (Claude, Anthropic) helped write the code, the analysis scripts and the paper;
the author directed all experimental decisions and checked all reported results.

## License

MIT (see `LICENSE`). Files under `sample/` come from the official starter kit (MIT, © 2026 jucls).
