"""Paso 17 — Contexto centrado en pocos papers: menos chunks, más grandes y de menos documentos.

Solo búsqueda (determinista con el rerank en caché de 10/16). Para cada pregunta con dato clave:
  1. rank() de main.py (primera fase + rerank de 50 con P(yes) por API, misma caché que envio3);
  2. puntuación por documento a partir de los 50 candidatos (ver DOC_SCORES);
  3. se eligen los K mejores documentos (fusionando casi duplicados opcionalmente, ver --no-dedup);
  4. semillas = candidatos de esos documentos con p >= τ (mínimo las 2 mejores de cada doc);
  5. cada semilla se expande ±w chunks del mismo doc ("win<w>"), o se toma la envolvente entre la
     primera y la última semilla del doc ("env", si cabe; si no, ventanas w=1);
  6. los tramos contiguos se unen y se escriben como un fragmento cada uno, hasta B tokens.

Mide: dato en el contexto, tokens medios, nº de documentos/fragmentos; y el techo de la elección de
documentos (¿el dato está en la unión de todos los chunks de los K docs?).
Base: envío 3 (10k en orden del rerank) y e3_filt (filtrado). Escribe out/doc_focus.md / .jsonl.
Uso: python 17_doc_focus.py
"""
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
_q = importlib.util.spec_from_file_location("qe", HERE / "16_query_expand.py")
qe = importlib.util.module_from_spec(_q); _q.loader.exec_module(qe)
e2e, rag, fc = qe.e2e, qe.rag, qe.fc

NEAR_DUP = [{"dones_kenjo_fec25", "Kenjo_2026_Nucl._Fusion_66_066014"}, {"dones_qiu_fec25", "Qiu_2025_Nucl._Fusion_65_122013"}, {"onesearch", "ax_2607_18796"}]


def doc_scores(cand, p, chunks, how):
    by = defaultdict(list)
    for r, c in enumerate(cand):
        by[chunks[c]["doc"]].append((p[c], r))
    out = {}
    for d, v in by.items():
        ps = sorted((x for x, _ in v), reverse=True)
        if how == "max":
            out[d] = ps[0] + 0.01 * len(ps)
        elif how == "top3":
            out[d] = sum(ps[:3])
        elif how == "sum":
            out[d] = sum(ps)
        elif how == "rrf":                                   # first-stage position, no rerank
            out[d] = sum(1 / (10 + r) for _, r in v)
    return sorted(out, key=lambda d: -out[d])


def pick_docs(ranked, k, dedup):
    out = []
    for d in ranked:
        if dedup and any(d in g and (g - {d}) & set(out) for g in NEAR_DUP):
            continue
        out.append(d)
        if len(out) == k:
            break
    return out


def spans_for(doc, seeds, mode, doc_range, ntok, budget_left):
    lo, hi = doc_range[doc]
    if mode == "env":
        a, b = min(seeds), max(seeds)
        if sum(ntok[i] for i in range(a, b + 1)) <= budget_left:
            return [(a, b)]
        mode = "win1"
    w = int(mode[3:])
    iv = sorted((max(lo, s - w), min(hi, s + w)) for s in seeds)
    merged = []
    for a, b in iv:
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    best = {s: r for r, s in enumerate(seeds)}                  # seeds are in rank order
    return sorted(merged, key=lambda ab: min(best[s] for s in seeds if ab[0] <= s <= ab[1]))


def render(spans, chunks, ntok, budget):
    parts, used = [], 0
    for a, b in spans:
        idx = list(range(a, b + 1))
        while idx:
            n = sum(ntok[i] for i in idx) + 20
            if used + n <= budget:
                break
            idx = idx[:-1]                                       # trim the tail of a span that does not fit
        if not idx:
            continue
        secs = []
        for i in idx:
            s = chunks[i]["section"]
            if not secs or secs[-1] != s:
                secs.append(s)
        body = "\n\n".join(chunks[i]["text"] for i in idx)
        parts.append(f"[Fragment {len(parts) + 1}] Source: {chunks[a]['title']} › {' / '.join(secs)}\n{body}")
        used += sum(ntok[i] for i in idx) + 20
    return "\n\n".join(parts), used, len(parts)


def main():
    api = e2e.Api("qwen/qwen3-32b", {"provider": {"require_parameters": True}, "reasoning": {"enabled": False}}, "qexp")
    index = rag.build_index(str(e2e.PDFS), embed_model_path=e2e.BGE)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(e2e.TOK)
    e2e.install(api, tok, index)
    fake = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65_536), device="cpu")
    chunks = index.chunks
    ntok = [len(tok.encode(c["text"], add_special_tokens=False)) for c in chunks]
    doc_range = {}
    for i, c in enumerate(chunks):
        a, _ = doc_range.get(c["doc"], (i, i))
        doc_range[c["doc"]] = (a, i)
    its = qe.items()

    configs = [(how, k, mode, B, True) for how in ("top3", "max", "sum") for k in (1, 2, 3)
               for mode in ("win1", "win2", "env") for B in (4000, 6000, 10000)]
    configs += [("top3", k, m, B, False) for k in (2, 3) for m in ("win1", "env") for B in (6000, 10000)]
    configs += [("rrf", k, "win1", 6000, True) for k in (1, 2, 3)]

    res, dump = defaultdict(dict), []
    for it in its:
        q, g = it["question"], it["keys"]
        order, p = rag.rank(q, index, tok, fake, None, rerank=True)
        cand = [c for c in order if c in p]
        r = res[it["id"]]
        r["envio3_10k"] = (fc.hit(rag.build_context(order, index, tok, max_tokens=10_000), g), None)
        keep = [c for c in order if p.get(c, 0.0) >= rag.RERANK_TAU]
        ko = keep if len(keep) >= rag.RERANK_MIN_KEEP else order[:rag.RERANK_MIN_KEEP]
        ctx = rag.build_context(ko, index, tok, max_tokens=10_000, neighbours=len(ko))
        r["e3_filt"] = (fc.hit(ctx, g), len(tok.encode(ctx, add_special_tokens=False)))
        ranked = {how: doc_scores(cand, p, chunks, how) for how in ("top3", "max", "sum", "rrf")}
        for k in (1, 2, 3):                                      # ceiling: fact anywhere in the K docs
            docs = pick_docs(ranked["top3"], k, True)
            full = "\n".join(chunks[i]["text"] for d in docs for i in range(doc_range[d][0], doc_range[d][1] + 1))
            r[f"ceil_k{k}"] = (fc.hit(full, g), None)
        for how, k, mode, B, dedup in configs:
            docs = pick_docs(ranked[how], k, dedup)
            spans, left = [], B
            for d in docs:
                seeds = [c for c in cand if chunks[c]["doc"] == d and p[c] >= rag.RERANK_TAU]
                if len(seeds) < 2:
                    seeds = ([c for c in cand if chunks[c]["doc"] == d])[:2]
                sp = spans_for(d, seeds, mode, doc_range, ntok, left)
                spans += sp
                left -= sum(ntok[i] for a, b in sp for i in range(a, b + 1))
            # interleave by doc rank already (doc 1 spans first); render to budget
            ctx, used, nfr = render(spans, chunks, ntok, B)
            name = f"{how}|k{k}|{mode}|{B // 1000}k" + ("" if dedup else "|nodedup")
            r[name] = (fc.hit(ctx, g), used, nfr)
        dump.append(dict(id=it["id"], src=it["src"], docs=ranked["top3"][:3], res=r))
        print(it["id"], ranked["top3"][:2], {kk: v[0] for kk, v in r.items() if kk.startswith(("envio3", "e3_", "ceil", "top3|k2|win1"))}, flush=True)
    print(f"API: {api.stats}", flush=True)

    sets = [("sample", lambda it: it["src"] == "sample"), ("ext IA", lambda it: it["src"] == "extended" and it["domain"] != "DONES"),
            ("ext DONES", lambda it: it["src"] == "extended" and it["domain"] == "DONES"),
            ("synth DONES", lambda it: it["src"] == "synthetic"), ("todas", lambda it: True)]
    names = list(res[its[0]["id"]])
    L = ["# Contexto centrado en pocos papers (17_doc_focus.py)\n",
         "Dato en el contexto (regex de fact_keys / facts_dones). tok = tokens medios del contexto; fr = fragmentos medios.\n",
         "| variante | " + " | ".join(f"{s} (n={sum(f(it) for it in its)})" for s, f in sets) + " | tok | fr |",
         "|---|" + "---|" * (len(sets) + 2)]
    for nm in names:
        cells = [str(sum(res[it["id"]][nm][0] for it in its if f(it))) for _, f in sets]
        vals = [res[it["id"]][nm] for it in its]
        tk = [v[1] for v in vals if len(v) > 1 and v[1] is not None]
        fr = [v[2] for v in vals if len(v) > 2]
        L.append(f"| {nm} | " + " | ".join(cells) + f" | {sum(tk) / len(tk):.0f} |" if tk else f"| {nm} | " + " | ".join(cells) + " | | |")
        if fr:
            L[-1] += f" {sum(fr) / len(fr):.1f} |"
    base = "envio3_10k"
    L.append("\n## Diferencias frente a envio3_10k (variantes top3|k2/k3)\n")
    for nm in [n for n in names if n.startswith("top3|k") and "nodedup" not in n]:
        gain = [it["id"] for it in its if res[it["id"]][nm][0] and not res[it["id"]][base][0]]
        loss = [it["id"] for it in its if not res[it["id"]][nm][0] and res[it["id"]][base][0]]
        L.append(f"- {nm}: +{gain} −{loss}")
    (HERE / "out" / "doc_focus.md").write_text("\n".join(L), encoding="utf-8")
    with (HERE / "out" / "doc_focus.jsonl").open("w", encoding="utf-8") as fo:
        for d in dump:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
