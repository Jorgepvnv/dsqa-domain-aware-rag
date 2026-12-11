"""
Paso 7 — Evaluación de 03_rag/main.py tal cual (sin manifest: títulos inferidos).

Importa 03_rag/main.py, construye su índice sobre proxy_corpus/pdfs usando el markdown de
Docling ya cacheado (RAG_MD_CACHE=cache/docling_md) y mide la primera fase (bge + BM25,
wrrf k=10 wb=0.5) con las métricas de 03_clean_eval (doc_mrr, doc_hit@k, share…).

Uso: python 07_main_eval.py [--titles-only]
Escribe out/main_eval.md, out/main_titles.csv
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
os.environ.setdefault("RAG_MD_CACHE", str(HERE / "cache" / "docling_md"))
os.environ.setdefault("RAG_EMB_CACHE", str(HERE / "cache"))

_s = importlib.util.spec_from_file_location("ce", HERE / "03_clean_eval.py")
ce = importlib.util.module_from_spec(_s); _s.loader.exec_module(ce)
an = ce.an
_m = importlib.util.spec_from_file_location("rag", HERE.parent.parent / "03_rag" / "main.py")
rag = importlib.util.module_from_spec(_m); _m.loader.exec_module(rag)

PDFS = HERE.parent / "pdfs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--titles-only", action="store_true")
    ap.add_argument("--pymupdf", action="store_true", help="index built with USE_DOCLING=False")
    a = ap.parse_args()
    rag.USE_DOCLING = not a.pymupdf
    sfx = "_pymupdf" if a.pymupdf else ""

    docs, man = an.load_corpus("docling")
    # títulos inferidos frente a los del manifest
    rows = []
    for d in docs:
        md = (HERE / "cache" / "docling_md" / f"{d['stem']}.md").read_text(encoding="utf-8")
        clean = rag.clean_markdown(md)
        meta = rag._pdf_meta_title(PDFS / f"{d['stem']}.pdf")
        rows.append(dict(stem=d["stem"], manifest=d["title"] if d["in_manifest"] else "",
                         analysis_title=d["title"], meta=meta, guessed=rag._guess_title(clean, meta)))
    T = pd.DataFrame(rows)
    T.to_csv(an.OUT / "main_titles.csv", index=False)
    print(T[["stem", "guessed", "analysis_title"]].to_string(max_colwidth=70))
    print("sin título inferido:", (T.guessed == "").sum())
    if a.titles_only:
        return

    from transformers import AutoTokenizer
    mtok = AutoTokenizer.from_pretrained(an.MODELS["minilm"]["path"])
    index = rag.build_index(str(PDFS), embed_model_path=an.MODELS["bge"]["path"])
    ch = pd.DataFrame(index.chunks).rename(columns={"doc": "stem"})
    ch["tokens"] = [len(e) for e in mtok(ch.emb_text.tolist(), add_special_tokens=True, truncation=False)["input_ids"]]

    base_ch = ce.build_chunks(docs, "base", mtok)
    gold, lax = ce.load_gold(docs, man, base_ch, np.load(an.CACHE / "emb_minilm.npy"))
    qa = json.loads(an.QA.read_text(encoding="utf-8"))
    R = {"main.py first stage (wrrf)": [index.first_stage(q["question"]) for q in qa]}
    # denso solo, para comparar con clean_tok512 + dense_bge del análisis
    Q = index.embedder.encode([rag.QUERY_PREFIX + q["question"] for q in qa], normalize_embeddings=True)
    R["main.py dense only"] = [np.argsort(-(index.E @ Q[i]))[:400].tolist() for i in range(len(qa))]
    summ, perq = ce.evaluate(ch, "main", R, qa, gold, lax)
    S = pd.DataFrame(summ)
    cols = ["method", "gold", "n_q", "doc_mrr", "doc_hit@1", "doc_hit@3", "doc_hit@5", "hit@budget", "share", "n_ctx"]
    P = pd.DataFrame(perq)
    piv = P.pivot_table(index=["qid", "domain"], columns="method", values="first_doc").astype("Int64")
    L = ["# Evaluación de 03_rag/main.py (primera fase, títulos inferidos)\n",
         f"Chunks: {len(ch)}; documentos sin título inferido: {(T.guessed == '').sum()}\n",
         S[cols].to_markdown(index=False) + "\n",
         "## Rango del primer documento gold por pregunta\n", piv.to_markdown() + "\n"]
    (an.OUT / f"main_eval{sfx}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
