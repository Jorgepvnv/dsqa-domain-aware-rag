"""Paso 16 — Expansión de la consulta: respuesta hipotética (HyDE) y términos clave para BM25.

Solo búsqueda (primera fase de 03_rag/main.py, sin rerank), así que no le afecta el ruido de la generación.
Para cada pregunta con dato clave (fact_keys.json: ejemplo + ampliado; facts_dones.json: sintéticas) mide
el primer k tal que los k primeros chunks del ranking contienen el dato (todos los grupos de regex).
hit@50 = el dato entra en el grupo que juzga el rerank (RERANK_TOP); hit@10 ≈ entra en el contexto.

Métodos (todos fusionan listas con la misma wrrf de main.py):
  base        dense(q) + BM25(q)                                   (= main.py)
  kw          + BM25(términos clave generados)                      peso KW_W
  hyde        + dense(respuesta hipotética) + BM25(respuesta hip.)  pesos 1 y BM25_WEIGHT
  hyde+kw     las dos cosas

La respuesta hipotética y los términos los genera qwen/qwen3-32b por OpenRouter (caché en
cache/api_cache_qexp.jsonl; unos 200 llamadas, céntimos). Escribe out/query_expand.md.
Uso: python 16_query_expand.py [--kw-w 0.25] [--hyde-w 1.0]
"""
import argparse
import importlib.util
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
os.environ.setdefault("RAG_MD_CACHE", str(HERE / "cache" / "docling_md"))
os.environ.setdefault("RAG_EMB_CACHE", str(HERE / "cache"))
_e = importlib.util.spec_from_file_location("e2e", HERE / "10_e2e_eval.py")
e2e = importlib.util.module_from_spec(_e); _e.loader.exec_module(e2e)
rag = e2e.rag
_f = importlib.util.spec_from_file_location("fc", HERE / "15_fact_ctx.py")
fc = importlib.util.module_from_spec(_f); _f.loader.exec_module(fc)

HYDE_PROMPT = (
    "Write a short passage (about 100 words) that could appear in the scientific paper that answers "
    "the question below. Use the technical terms, names, acronyms and kind of numbers such a paper "
    "would use. Write only the passage.\n\nQuestion: {q}"
)
KW_PROMPT = (
    "List 5 to 10 search keywords or short phrases (technical terms, names, acronyms, words that "
    "a passage answering this question would contain, including synonyms of the question's words). "
    "One per line, no numbering, no explanations.\n\nQuestion: {q}"
)


def items():
    keys, skip = fc.load_keys()
    out = []
    qa = json.loads(e2e.QA.read_text(encoding="utf-8"))
    for q in qa:
        out.append(dict(id=q["id"], src="sample", domain=q.get("domain", ""), question=q["question"]))
    for q in json.loads((HERE / "eval_extended.json").read_text(encoding="utf-8")):
        out.append(dict(id=q["id"], src="extended", domain=q["domain"], question=q["question"]))
    for q in json.loads((HERE / "facts_dones.json").read_text(encoding="utf-8")):
        out.append(dict(id=q["id"], src="synthetic", domain="DONES", question=q["question"]))
    return [dict(it, keys=keys[it["id"]]) for it in out if it["id"] in keys and it["id"] not in skip]


def first_k(order, chunks, groups, kmax=200):
    """Smallest k such that the concatenation of the top-k chunks contains every group (None if > kmax)."""
    ok = [False] * len(groups)
    for k, c in enumerate(order[:kmax], 1):
        t = fc.norm(chunks[c]["emb_text"])
        for g, grp in enumerate(groups):
            if not ok[g]:
                alts = grp if isinstance(grp, list) else [grp]
                ok[g] = any(re.search(p, t, re.I | re.S) for p in alts)
        if all(ok):
            return k
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kw-w", type=float, default=0.25)
    ap.add_argument("--hyde-w", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rerank", action="store_true", help="also final context (rerank by API + filter, as e3_filt)")
    ap.add_argument("--no-filter", action="store_true", help="final context = 10k tokens in rerank order (envío 3)")
    a = ap.parse_args()

    api = e2e.Api("qwen/qwen3-32b", {"provider": {"require_parameters": True}, "reasoning": {"enabled": False}}, "qexp")
    index = rag.build_index(str(e2e.PDFS), embed_model_path=e2e.BGE)
    its = items()

    if a.rerank:
        from types import SimpleNamespace
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(e2e.TOK)
        e2e.install(api, tok, index)                      # rag.llm_scores -> P(yes) by API (same cache as 10)
        fake = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65_536), device="cpu")
        real_first = index.first_stage

    def in_ctx(q, order0, groups):
        index.first_stage = lambda question, depth=400: order0
        try:
            order, p = rag.rank(q, index, tok, fake, None, rerank=True)
        finally:
            index.first_stage = real_first
        if a.no_filter:
            ctx = rag.build_context(order, index, tok, max_tokens=rag.MAX_CONTEXT_TOKENS)
            return fc.hit(ctx, groups)
        keep = [c for c in order if p.get(c, 0.0) >= rag.RERANK_TAU]
        order = keep if len(keep) >= rag.RERANK_MIN_KEEP else order[:rag.RERANK_MIN_KEEP]
        ctx = rag.build_context(order, index, tok, max_tokens=rag.MAX_CONTEXT_TOKENS, neighbours=len(order))
        return fc.hit(ctx, groups)

    def gen(prompt, n):
        return api.chat([{"role": "user", "content": prompt}], max_tokens=n)["content"].strip()
    with ThreadPoolExecutor(a.workers) as ex:
        hyps = list(ex.map(lambda it: gen(HYDE_PROMPT.format(q=it["question"]), 220), its))
        kws = list(ex.map(lambda it: gen(KW_PROMPT.format(q=it["question"]), 100), its))
    print(f"API: {api.stats}", flush=True)

    def dense(text, prefix):
        v = index.embedder.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False)[0]
        s = index.E @ v
        if index.view_E is not None and len(index.view_ids):
            s[index.view_ids] = np.maximum(s[index.view_ids], index.view_E @ v)
        return np.argsort(-s)[:400].tolist()

    def bm(text):
        return np.argsort(-index.bm25.get_scores(rag.bm25_tok(text)))[:400].tolist()

    W, K = rag.BM25_WEIGHT, rag.FUSION_K
    res, dump = {}, []
    for it, h, kw in zip(its, hyps, kws):
        q = it["question"]
        dq, bq = dense(q, rag.QUERY_PREFIX), bm(q)
        dh, bh, bk = dense(h, ""), bm(h), bm(kw.replace("\n", " "))
        orders = {
            "base": rag.wrrf([dq, bq], [1.0, W], K),
            "kw": rag.wrrf([dq, bq, bk], [1.0, W, a.kw_w], K),
            "hyde": rag.wrrf([dq, bq, dh, bh], [1.0, W, a.hyde_w, W * a.hyde_w], K),
            "hyde+kw": rag.wrrf([dq, bq, dh, bh, bk], [1.0, W, a.hyde_w, W * a.hyde_w, a.kw_w], K),
            "hyde_d+kw": rag.wrrf([dq, bq, dh, bk], [1.0, W, 0.5, a.kw_w], K),   # HyDE dense only, half weight
        }
        assert orders["base"][:50] == index.first_stage(q)[:50] or rag.USE_TITLE_ROUTING
        res[it["id"]] = {m: first_k(o, index.chunks, it["keys"]) for m, o in orders.items()}
        if a.rerank:
            res[it["id"]].update({m + "|ctx": in_ctx(q, o, it["keys"]) for m, o in orders.items()})
        dump.append(dict(id=it["id"], src=it["src"], hyde=h, kw=kw, k=res[it["id"]]))
    print(f"API: {api.stats}", flush=True)

    methods = ["base", "kw", "hyde", "hyde+kw", "hyde_d+kw"]
    if a.rerank:
        L0 = ["## Contexto final (rerank de 50 + filtro τ=0,5 / mín. 5, como e3_filt): ¿está el dato?\n",
              "| conjunto | n | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
        for name, f in [("sample", lambda it: it["src"] == "sample"), ("extended", lambda it: it["src"] == "extended"),
                        ("synthetic DONES", lambda it: it["src"] == "synthetic"), ("todas", lambda it: True)]:
            sel = [it["id"] for it in its if f(it)]
            L0.append(f"| {name} | {len(sel)} | " + " | ".join(str(sum(res[i][m + '|ctx'] for i in sel)) for m in methods) + " |")
        diff = [(i, [m for m in methods if res[i][m + '|ctx'] != res[i]['base|ctx']]) for i in res]
        L0.append("\nCambian frente a base: " + "; ".join(
            f"{i} ({'+' if not res[i]['base|ctx'] else '−'}: {', '.join(ms)})" for i, ms in diff if ms) + "\n")
        print("\n".join(L0))
    L = [f"# Expansión de la consulta (primera fase, sin rerank)\n",
         f"kw_w={a.kw_w}, hyde_w={a.hyde_w}. k = puesto en que los k primeros chunks contienen el dato.\n",
         "| conjunto | n | " + " | ".join(f"{m} @10 / @50" for m in methods) + " |",
         "|---|---|" + "---|" * len(methods)]
    groups = [("sample", lambda it: it["src"] == "sample"), ("extended IA", lambda it: it["src"] == "extended" and it["domain"] != "DONES"),
              ("extended DONES", lambda it: it["src"] == "extended" and it["domain"] == "DONES"),
              ("synthetic DONES", lambda it: it["src"] == "synthetic"), ("todas", lambda it: True)]
    for name, f in groups:
        sel = [it["id"] for it in its if f(it)]
        cells = []
        for m in methods:
            ks = [res[i][m] for i in sel]
            cells.append(f"{sum(k is not None and k <= 10 for k in ks)} / {sum(k is not None and k <= 50 for k in ks)}")
        L.append(f"| {name} | {len(sel)} | " + " | ".join(cells) + " |")
    L += ["\n## Cambios frente a base (puesto k; None = fuera de 200)\n", "| id | src | " + " | ".join(methods) + " |",
          "|---|---|" + "---|" * len(methods)]
    for it in its:
        r = res[it["id"]]
        if len({r[m] for m in methods}) > 1:
            L.append(f"| {it['id']} | {it['src']} | " + " | ".join(str(r[m]) for m in methods) + " |")
    (HERE / "out" / "query_expand.md").write_text("\n".join(L), encoding="utf-8")
    with (HERE / "out" / "query_expand.jsonl").open("w", encoding="utf-8") as fo:
        for d in dump:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
