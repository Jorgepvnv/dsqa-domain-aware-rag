"""
Paso 5 — Fusión ponderada BM25+denso y reranker cross-encoder.

Sobre los chunks de 03_clean_eval.py (por defecto clean_tok512, embeddings bge ya cacheados):
  - Fusión RRF ponderada: score = w_d/(k+r_denso) + w_b/(k+r_bm25), con varios w_b y k.
  - Reranker (por defecto BAAI/bge-reranker-v2-m3, CrossEncoder) sobre los candidatos de:
      dense50          top-50 del denso bge
      dense30+bm25_20  top-30 denso ∪ top-20 BM25 (BM25 como fuente extra de candidatos)
      wrrf50           top-50 de la mejor fusión ponderada
    El ranking final = candidatos reordenados + resto del ranking original (para las
    métricas de presupuesto de contexto).
Las puntuaciones del reranker se guardan en cache/rerank_<modelo>_<config>.json por
(qid, chunk) para no recalcular pares repetidos entre ejecuciones.

Uso: python 05_rerank.py [--config clean_tok512] [--reranker BAAI/bge-reranker-v2-m3]
                          [--max-length 640] [--top 50]
Escribe out/rerank_report.md, out/rerank_eval.csv, out/rerank_per_question.csv.
"""

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
_s = importlib.util.spec_from_file_location("ce", HERE / "03_clean_eval.py")
ce = importlib.util.module_from_spec(_s); _s.loader.exec_module(ce)
an = ce.an


def wrrf(lists, weights, k=60):
    sc = {}
    for rl, w in zip(lists, weights):
        if w == 0:
            continue
        for r, i in enumerate(rl):
            sc[i] = sc.get(i, 0.0) + w / (k + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="clean_tok512")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--max-length", type=int, default=640)
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    mtok = AutoTokenizer.from_pretrained(an.MODELS["minilm"]["path"])
    docs, man = an.load_corpus("docling")
    for d in docs:
        d["clean"] = ce.clean_markdown(d["text"])
    ch = ce.build_chunks(docs, a.config, mtok)
    base_ch = ce.build_chunks(docs, "base", mtok)
    gold, lax = ce.load_gold(docs, man, base_ch, np.load(an.CACHE / "emb_minilm.npy"))
    qa = json.loads(an.QA.read_text(encoding="utf-8"))
    qs = [q["question"] for q in qa]

    # rankings base
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([an.bm25_tok(t) for t in ch.emb_text])
    BMr = [list(np.argsort(-bm.get_scores(an.bm25_tok(q)))[:400]) for q in qs]
    E = ce.embed(ch, a.config, "bge")
    Q = an.embed_queries(qs, "bge")
    Dr = [list(np.argsort(-(E @ Q[i]))[:400]) for i in range(len(qs))]
    del E; gc.collect()

    R = {"dense_bge": Dr, "bm25": BMr}
    for k in (10, 60):
        for wb in (0.1, 0.25, 0.5, 1.0):
            R[f"wrrf k={k} wb={wb}"] = [wrrf([Dr[i], BMr[i]], [1.0, wb], k) for i in range(len(qs))]
    s0, _ = ce.evaluate(ch, a.config, R, qa, gold, lax)
    S0 = pd.DataFrame(s0)
    fus = S0[(S0.gold == "estricto") & S0.method.str.startswith("wrrf")].sort_values(["doc_mrr", "share"], ascending=False)
    best_wrrf = fus.method.iloc[0]
    print("mejor fusión ponderada:", best_wrrf, flush=True)

    # candidatos para el reranker (solo preguntas con gold, para ahorrar CPU)
    evalq = [i for i, q in enumerate(qa) if gold.get(q["id"])]
    T = a.top
    cand = {
        "dense50": {i: Dr[i][:T] for i in evalq},
        "dense30+bm25_20": {i: list(dict.fromkeys(Dr[i][:int(T * .6)] + BMr[i][:int(T * .4)])) for i in evalq},
        "wrrf50": {i: R[best_wrrf][i][:T] for i in evalq},
    }
    base_of = {"dense50": Dr, "dense30+bm25_20": Dr, "wrrf50": R[best_wrrf]}

    tag = a.reranker.split("/")[-1]
    cache_f = an.CACHE / f"rerank_{tag}_{a.config}_{a.max_length}.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    todo = sorted({(i, int(c)) for cs in cand.values() for i, l in cs.items() for c in l
                   if f"{qa[i]['id']}:{int(c)}" not in cache})
    print(f"pares a puntuar: {len(todo)} (en caché: {len(cache)})", flush=True)
    if todo:
        from sentence_transformers import CrossEncoder
        ce_model = CrossEncoder(a.reranker, device="cpu", max_length=a.max_length)
        t0 = time.time()
        B = 64
        for s in range(0, len(todo), B):
            part = todo[s:s + B]
            sc = ce_model.predict([(qs[i], ch.emb_text.iloc[c]) for i, c in part], batch_size=4,
                                  show_progress_bar=False)
            for (i, c), v in zip(part, np.asarray(sc, dtype=float).ravel()):
                cache[f"{qa[i]['id']}:{c}"] = float(v)
            cache_f.write_text(json.dumps(cache))
            done = s + len(part)
            el = time.time() - t0
            print(f"[rerank] {done}/{len(todo)}  {el / done:.2f}s/par  ETA {el / done * (len(todo) - done) / 60:.0f} min",
                  flush=True)
        del ce_model; gc.collect()

    R2 = {"dense_bge": Dr, "bm25": BMr, best_wrrf: R[best_wrrf]}
    for name, cs in cand.items():
        rl = []
        for i in range(len(qs)):
            if i not in cs:
                rl.append(base_of[name][i]); continue
            c = cs[i]
            sc = [cache[f"{qa[i]['id']}:{int(x)}"] for x in c]
            top = [c[j] for j in np.argsort(-np.asarray(sc))]
            rest = [x for x in base_of[name][i] if x not in set(top)]
            rl.append(top + rest)
        R2[f"rerank[{name}]"] = rl
        # combinación: RRF del orden del reranker con el orden de la primera fase
        for wr in (1.0, 0.5):
            R2[f"rerank[{name}]⊕base wr={wr}"] = [
                wrrf([rl[i][:len(cs[i])], base_of[name][i][:len(cs[i])]], [wr, 1.0], 10) +
                [x for x in base_of[name][i] if x not in set(cs[i])] if i in cs else base_of[name][i]
                for i in range(len(qs))]
    s1, p1 = ce.evaluate(ch, a.config, R2, qa, gold, lax)
    S1 = pd.DataFrame(s1)
    stems = ch.stem.values
    rec = {name: np.mean([bool(gold[qa[i]["id"]] & {stems[c] for c in cs[i]}) for i in evalq]) for name, cs in cand.items()}

    cols = ["method", "doc_mrr", "doc_hit@1", "doc_hit@3", "doc_hit@5", "mrr", "hit@10", "hit@budget", "share", "n_ctx"]
    L = [f"# Fusión ponderada y reranker ({a.config}, {a.reranker}, max_length={a.max_length})\n",
         "## Fusión ponderada RRF (gold estricto)\n",
         S0[S0.gold == "estricto"][cols].sort_values("doc_mrr", ascending=False).to_markdown(index=False) + "\n",
         "## Reranker (gold estricto)\n",
         S1[S1.gold == "estricto"][cols].sort_values("doc_mrr", ascending=False).to_markdown(index=False) + "\n",
         "## Reranker (gold laxo)\n",
         S1[S1.gold == "laxo"][cols].sort_values("doc_mrr", ascending=False).to_markdown(index=False) + "\n",
         f"Recall de documento gold entre los candidatos: { {k: round(v, 3) for k, v in rec.items()} }\n"]
    P = pd.DataFrame(p1)
    piv = P.pivot_table(index=["qid", "domain"], columns="method", values="first_doc").astype("Int64")
    L += ["## Rango del primer documento gold por pregunta\n", piv.to_markdown() + "\n"]
    (an.OUT / "rerank_report.md").write_text("\n".join(L), encoding="utf-8")
    pd.concat([S0, S1]).to_csv(an.OUT / "rerank_eval.csv", index=False)
    P.to_csv(an.OUT / "rerank_per_question.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
