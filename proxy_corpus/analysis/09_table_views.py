"""
Paso 9 — ¿Por qué las tablas salen abajo y cómo subirlas?

Sobre las preguntas de 08 (ejemplo + sintéticas): rango del primer chunk con el dato
  - con la fusión de main.py, con el denso solo y con BM25 solo;
  - variante «vista de tabla»: cada chunk de tabla tiene un segundo embedding con
    prefijo + pie de tabla + las frases del documento que citan esa tabla («table 2»…);
    su puntuación densa es el máximo de las dos vistas. BM25 también indexa las frases.
Escribe out/table_views.md
"""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
_f = importlib.util.spec_from_file_location("fe", HERE / "08_fact_eval.py")
fe = importlib.util.module_from_spec(_f); _f.loader.exec_module(fe)
rag = fe.rag
import json
from rank_bm25 import BM25Okapi

CAP_NUM = re.compile(r"^(?:table|tab\.)\s*([\dIVX]+)", re.I)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def citing_sentences(index, ci, max_n=3):
    c = index.chunks[ci]
    m = CAP_NUM.match(c["text"])
    if not m:
        return []
    pat = re.compile(rf"\b(?:table|tab\.)\s*{re.escape(m.group(1))}\b", re.I)
    out = []
    for o in index.chunks:
        if o["doc"] != c["doc"] or o["kind"] != "prose":
            continue
        for s in SENT.split(o["text"]):
            if pat.search(s) and s not in out:
                out.append(s.strip())
    return out[:max_n]


def rank_of(order, h):
    return next((r + 1 for r, c in enumerate(order) if h[c]), None)


def main():
    qa = json.loads(fe.QA.read_text(encoding="utf-8"))
    items = [dict(id=q["id"], question=q["question"], facts=fe.FACTS[q["id"]]) for q in qa if q["id"] in fe.FACTS]
    items += json.loads((HERE / "facts_dones.json").read_text(encoding="utf-8"))
    index = rag.build_index(str(fe.PDFS), embed_model_path=fe.BGE)
    ch = index.chunks
    tab = [i for i, c in enumerate(ch) if c["kind"] == "table"]
    views = {}
    for i in tab:
        cap = ch[i]["text"].split("\n", 1)[0] if CAP_NUM.match(ch[i]["text"]) else ""
        cites = citing_sentences(index, i)
        if cap or cites:
            views[i] = ch[i]["prefix"] + "\n" + " ".join([cap] + cites)
    print(f"{len(tab)} table chunks, {len(views)} with a caption/citing view")
    vid = list(views)
    V = index.embedder.encode([views[i] for i in vid], normalize_embeddings=True, batch_size=16,
                              show_progress_bar=False).astype(np.float32)
    bm_texts = [c["emb_text"] + ("\n" + views[i] if i in views else "") for i, c in enumerate(ch)]
    bm2 = BM25Okapi([rag.bm25_tok(t) for t in bm_texts])

    rows = []
    for it in items:
        h = [fe.has(c["text"], it["facts"]) for c in ch]
        q = index.embedder.encode([rag.QUERY_PREFIX + it["question"]], normalize_embeddings=True,
                                  show_progress_bar=False)[0]
        s = index.E @ q
        dense = np.argsort(-s).tolist()
        bm = np.argsort(-index.bm25.get_scores(rag.bm25_tok(it["question"]))).tolist()
        s2 = s.copy()
        s2[vid] = np.maximum(s2[vid], V @ q)
        dense2 = np.argsort(-s2).tolist()
        bmv = np.argsort(-bm2.get_scores(rag.bm25_tok(it["question"]))).tolist()
        fuse = lambda d, b: rag.wrrf([d[:400], b[:400]], [1.0, rag.BM25_WEIGHT], rag.FUSION_K)
        hit_kind = next((ch[c]["kind"] for c in range(len(ch)) if h[c]), "")
        rows.append(dict(id=it["id"], kind=hit_kind, main=rank_of(fuse(dense, bm), h), dense=rank_of(dense, h),
                         bm25=rank_of(bm, h), views_dense=rank_of(dense2, h),
                         views_fused=rank_of(fuse(dense2, bmv), h)))
    D = pd.DataFrame(rows)
    def summ(col):
        r = D[col].fillna(10**4)
        return dict(method=col, mrr=round(float((1 / r).mean()), 3), top5=int((r <= 5).sum()),
                    top30=int((r <= 30).sum()), top50=int((r <= 50).sum()), median=float(r.median()))
    S = pd.DataFrame([summ(c) for c in ["main", "dense", "bm25", "views_dense", "views_fused"]])
    L = ["# Vistas de tabla (pie + frases que la citan)\n", f"{len(views)} de {len(tab)} chunks de tabla con vista\n",
         f"{len(D)} preguntas (dato en tabla: {(D.kind == 'table').sum()})\n",
         S.to_markdown(index=False) + "\n", "## Solo preguntas con el dato en una tabla\n"]
    Dt = D[D.kind == "table"]
    L.append(pd.DataFrame([dict(method=c, top5=int((Dt[c].fillna(1e4) <= 5).sum()), top30=int((Dt[c].fillna(1e4) <= 30).sum()),
                                mrr=round(float((1 / Dt[c].fillna(1e4)).mean()), 3)) for c in S.method]).to_markdown(index=False) + "\n")
    L += ["## Por pregunta\n", D.to_markdown(index=False)]
    (HERE / "out" / "table_views.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
