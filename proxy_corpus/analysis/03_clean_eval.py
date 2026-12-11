"""
Paso 3 — Variante «texto limpio» + chunking por tokens, comparada con el baseline.

Limpieza (clean_markdown):
  - portada IOP / Aalborg: todo hasta el final del bloque «You may also like»
  - secciones de back-matter: References, Bibliography, Acknowledg*, ORCID, Funding,
    CRediT, Data availability, Competing interests, ACM reference format, CCS concepts
    (y las secciones que siguen a References mientras sigan pareciendo bibliografía)
  - líneas repetidas >=3 veces en el documento (cabeceras/pies de página)
  - líneas de boilerplate (licencia, «To cite this article», E-mail, Received…)
  - marcas <!-- image -->

Chunking (chunk_sections): por secciones '##' de Docling, empaquetando párrafos hasta
max_tokens del embedder contando el prefijo «Título › Sección». Párrafos largos se
parten por frases y, si hace falta, por tokens. Las tablas (líneas '|') van en chunks
propios con su pie («Table N. …») delante. Solapamiento: últimas frases (≈15 %).
Secciones diminutas se funden con la siguiente.

Variantes evaluadas:
  base          chunks de main.py + título (embeddings ya cacheados por 02_analyze)
  clean_char    texto limpio + chunker de main.py + título      (efecto de la limpieza)
  clean_tok256  texto limpio + chunker por tokens (≤256 MiniLM) + «Título › Sección»
  clean_tok512  texto limpio + chunker por tokens (≤512 bge)    + «Título › Sección»

Métricas: las de 02_analyze (a nivel de chunk) + doc_mrr / doc_hit@k sobre la lista de
documentos deduplicada, comparables entre chunkings distintos.

Uso: python 03_clean_eval.py [--configs base,clean_char,clean_tok256,clean_tok512]
                              [--models minilm,bge]
Escribe out/clean_*.csv, out/clean_chunks_*.parquet y out/clean_report.md (se reescribe
tras cada variante, así que los resultados parciales son utilizables).
"""

import argparse
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("an", HERE / "02_analyze.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

CACHE, OUT = an.CACHE, an.OUT
TOK_PATH = {256: an.MODELS["minilm"]["path"], 512: an.MODELS["bge"]["path"]}
# qué modelos tienen sentido para cada variante (MiniLM truncaría chunks de 512)
CONFIG_MODELS = {"base": ["minilm", "bge"], "clean_char": ["minilm"],
                 "clean_tok256": ["minilm", "bge"], "clean_tok512": ["bge"]}

# ───────────────────────────── limpieza ─────────────────────────────

BACK_MATTER = re.compile(
    r"^(references?( and notes)?|bibliography|literature cited|acknowledge?ments?|acknowledgment|"
    r"orcid ids?|funding( information)?|credit authorship.*|author contributions?|data availability.*|"
    r"declaration of (competing|generative).*|competing interests?|conflicts? of interests?|"
    r"acm reference format:?|ccs concepts|you may also like|general rights|take down policy|"
    r"citation for published version.*)$", re.I)
BOILER = re.compile(
    r"^(to cite this article|view the article online|\(some figures may appear|original content from this work|"
    r"\[?of the creative commons|distribution of this work must|any further distribution|"
    r"\[?e-mail:|received \d|accepted for publication|published \d|author to whom any correspondence|"
    r"permission to make digital|publication rights licensed|© ?\d{4}|copyright ©)", re.I)
JOURNAL_LINE = re.compile(r"\(\d+pp\)\s*$|doi\.org/10\.1088")


def strip_iop_cover(lines):
    """Corta desde el inicio hasta el final del bloque «You may also like» (si está en las 80 primeras líneas)."""
    head = [i for i, l in enumerate(lines[:80]) if re.match(r"^#*\s*you may also like", l.strip(), re.I)]
    if not head:
        return lines
    i = head[0] + 1
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("#") or JOURNAL_LINE.search(s):
            break
        i += 1
    return lines[i:]


def is_ref_like(text):
    n = max(1, len(text))
    return len(an.REF_LINE.findall(text)) / max(1, n / 200) > 1.2 and len(re.findall(r"\b(19|20)\d{2}\b", text)) >= 2


def split_sections(lines):
    """[(heading, [líneas])]; heading '' para lo que precede al primer '#'."""
    secs, cur_h, cur = [], "", []
    for l in lines:
        if re.match(r"^#{1,6}\s", l):
            secs.append((cur_h, cur))
            cur_h, cur = l.lstrip("#").strip(), []
        else:
            cur.append(l)
    secs.append((cur_h, cur))
    return secs


MD_LINK = re.compile(r"\[([^\]]*)\]\((?:https?|mailto):[^)]*\)")


def clean_markdown(md):
    lines = [l for l in md.splitlines() if l.strip() != "<!-- image -->"]
    lines = strip_iop_cover(lines)
    lines = [MD_LINK.sub(r"\1", l) for l in lines]
    # línea de revista «Nucl. Fusion 65 (2025) 122012 (20pp)» y DOI sueltos
    lines = [l for l in lines if not re.fullmatch(r"\s*(.*\(\d+pp\)|https?://doi\.org/\S+|doi:\s*\S+)\s*", l, re.I)]
    # cabeceras/pies repetidos (no tablas ni headings)
    cnt = Counter(l.strip() for l in lines if l.strip() and not l.lstrip().startswith(("|", "#")) and len(l.strip()) < 120)
    rep = {l for l, n in cnt.items() if n >= 3 and not re.fullmatch(r"[-*•]?\s*", l)}
    lines = [l for l in lines if l.strip() not in rep and not BOILER.match(l.strip().lstrip("-[ "))]
    out, in_refs = [], False
    for h, body in split_sections(lines):
        hn = re.sub(r"^[0-9IVXA-Z]{0,4}[.)]?\s*", "", h).strip() if h else ""
        text = "\n".join(body)
        if h and (BACK_MATTER.match(hn) or BACK_MATTER.match(h)):
            in_refs = in_refs or bool(re.match(r"^(references?|bibliography|literature)", hn, re.I))
            continue
        if in_refs:
            if is_ref_like(text) or not text.strip():
                continue
            in_refs = False          # p.ej. un apéndice tras la bibliografía
        if h:
            out.append(f"## {h}")
        out.extend(body)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ───────────────────────────── chunking por tokens ─────────────────────────────

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


class Chunker:
    def __init__(self, max_tokens, tok, overlap=0.15, min_section=40):
        self.max, self.tok = max_tokens, tok
        self.overlap = int(max_tokens * overlap)
        self.min_section = min_section

    def n(self, s):
        return len(self.tok(s, add_special_tokens=False)["input_ids"])

    def hard_split(self, s, budget):
        ids = self.tok(s, add_special_tokens=False)["input_ids"]
        return [self.tok.decode(ids[i:i + budget]) for i in range(0, len(ids), budget)]

    def units(self, para, budget):
        """Parte un párrafo en frases (y, si no basta, en trozos de tokens): [(texto, empieza_párrafo)]."""
        out = []
        for s in SENT_SPLIT.split(para):
            out.extend([s] if self.n(s) <= budget else self.hard_split(s, budget))
        return [(u, k == 0) for k, u in enumerate(out)]

    @staticmethod
    def join(units):
        return "".join(("\n" if new and i else (" " if i else "")) + u for i, (u, new) in enumerate(units))

    def pack(self, prefix, paras):
        budget = self.max - 8 - self.n(prefix + "\n")      # [CLS]/[SEP] + margen de unión
        units = [u for p in paras for u in self.units(p, budget)]
        chunks, cur, cur_n = [], [], 0
        for u in units:
            un = self.n(u[0])
            if cur and cur_n + un + 1 > budget:
                chunks.append(cur)
                tail, tn = [], 0                    # solapamiento: últimas frases
                for s in reversed(cur):
                    sn = self.n(s[0])
                    if tn + sn > self.overlap:
                        break
                    tail.insert(0, s); tn += sn + 1
                cur, cur_n = (tail, tn) if tn + un + 1 <= budget else ([], 0)
            cur.append(u); cur_n += un + 1
        if cur:
            chunks.append(cur)
        return [self.join(c) for c in chunks]

    def table_chunks(self, prefix, caption, table):
        flat = re.sub(r"\|?-{3,}\|?", " ", table)
        flat = re.sub(r"\s*\|\s*", " | ", flat).strip(" |")
        flat = re.sub(r"[ \t]{2,}", "  ", flat)
        head = (caption + "\n") if caption else ""
        budget = self.max - 2 - self.n(prefix + "\n" + head)
        return [head + p for p in self.hard_split(flat, max(32, budget))] if self.n(flat) > budget else [head + flat]

    def chunk_doc(self, title, md):
        rows, pending = [], []
        for h, body in split_sections(md.splitlines()):
            paras = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
            if not paras and not h:
                continue
            # tablas fuera; su pie (párrafo anterior que empieza por Table/Tab.) va con ellas
            prose, tables = [], []
            for p in paras:
                if sum(l.lstrip().startswith("|") for l in p.splitlines()) >= 1:
                    cap = prose.pop() if prose and re.match(r"^(table|tab\.)\s*[\dIVX]", prose[-1], re.I) else ""
                    tables.append((cap, p))
                else:
                    prose.append(p)
            sec = h if h and h.lower().strip(" .") != title.lower().strip(" .") else "Front matter"
            if pending:
                prose = pending + prose
                pending = []
            if not tables and self.n(" ".join(prose)) < self.min_section:
                pending = [f"{h}: " + " ".join(prose) if h else " ".join(prose)] if (prose or h) else []
                continue
            prefix = f"{title} › {sec}" if title else sec
            for c in self.pack(prefix, prose):
                rows.append(dict(section=sec, prefix=prefix, text=c, kind="prose"))
            for cap, t in tables:
                for c in self.table_chunks(prefix, cap, t):
                    rows.append(dict(section=sec, prefix=prefix, text=c, kind="table"))
        if pending:
            prefix = f"{title} › {sec}" if title else sec
            rows.append(dict(section=sec, prefix=prefix, text=" ".join(pending), kind="prose"))
        return rows


# ───────────────────────────── construcción de chunks ─────────────────────────────

def build_chunks(docs, config, minilm_tok):
    rows = []
    if config == "base":
        for d in docs:
            for k, c in enumerate(an.chunk_markdown(d["text"])):
                rows.append(dict(stem=d["stem"], domain=d["domain"], title=d["title"], idx=k, text=c,
                                 emb_text=d["title"] + "\n" + c, kind=""))
    elif config == "clean_char":
        for d in docs:
            for k, c in enumerate(an.chunk_markdown(d["clean"])):
                rows.append(dict(stem=d["stem"], domain=d["domain"], title=d["title"], idx=k, text=c,
                                 emb_text=d["title"] + "\n" + c, kind=""))
    else:
        from transformers import AutoTokenizer
        mt = int(config.rsplit("tok", 1)[1])
        ck = Chunker(mt, AutoTokenizer.from_pretrained(TOK_PATH[mt]))
        for d in docs:
            for k, r in enumerate(ck.chunk_doc(d["title"], d["clean"])):
                rows.append(dict(stem=d["stem"], domain=d["domain"], title=d["title"], idx=k, text=r["text"],
                                 emb_text=r["prefix"] + "\n" + r["text"], kind=r["kind"], section=r["section"]))
    ch = pd.DataFrame(rows)
    # tokens MiniLM del texto que entra en el contexto (base: como en 02_analyze, sin título)
    ctx = ch.text if config == "base" else ch.emb_text
    ch["tokens"] = [len(e) for e in minilm_tok(ctx.tolist(), add_special_tokens=True, truncation=False)["input_ids"]]
    ch["emb_tokens"] = [len(e) for e in minilm_tok(ch.emb_text.tolist(), add_special_tokens=True, truncation=False)["input_ids"]]
    ch["ctype"] = ch.text.map(an.chunk_type)
    return ch


def embed(ch, config, mk):
    if config == "base":                       # reutiliza los cacheados por 02_analyze
        e = np.load(CACHE / f"emb_{mk}_title.npy")
        assert len(e) == len(ch), "los embeddings base no coinciden con los chunks; ejecuta 02_analyze"
        return e
    h = hashlib.md5("\x00".join(ch.emb_text).encode()).hexdigest()[:10]
    f = CACHE / f"emb_{config}_{mk}_{h}.npy"
    if f.exists():
        return np.load(f)
    from sentence_transformers import SentenceTransformer
    cfg = an.MODELS[mk]
    m = SentenceTransformer(cfg["path"], device="cpu")
    e = m.encode([cfg["dprefix"] + t for t in ch.emb_text], normalize_embeddings=True, batch_size=16,
                 show_progress_bar=True).astype(np.float32)
    np.save(f, e)
    return e


# ───────────────────────────── evaluación ─────────────────────────────

def load_gold(docs, man, base_ch, E_minilm):
    present = {d["stem"] for d in docs}
    gold = defaultdict(set)
    for _, r in man.iterrows():
        for q in str(r.sample_qids).split("|"):
            if q.strip().isdigit() and r.stem in present:
                gold[int(q)].add(r.stem)
    for q, extra in an.EXTRA_GOLD.items():
        gold[q].update(e for e in extra if e in present)
    stems = [d["stem"] for d in docs]
    mask = ~base_ch.ctype.isin(["references", "short"]).values
    C = np.stack([E_minilm[(base_ch.stem.values == s) & mask].mean(0) for s in stems])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    lax = {q: set(g) for q, g in gold.items()}
    for q, g in gold.items():
        for s in g:
            lax[q].update(stems[j] for j in np.where(C[stems.index(s)] @ C.T >= 0.88)[0])
    return gold, lax


def rankings_for(ch, config, models, qs):
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([an.bm25_tok(t) for t in ch.emb_text])
    R = {"bm25": [list(np.argsort(-bm.get_scores(an.bm25_tok(q)))[:400]) for q in qs]}
    for mk in models:
        E = embed(ch, config, mk)
        Q = an.embed_queries(qs, mk)
        R[f"dense_{mk}"] = [list(np.argsort(-(E @ Q[i]))[:400]) for i in range(len(qs))]
        R[f"hybrid_{mk}"] = [an.rrf([R[f"dense_{mk}"][i], R["bm25"][i]]) for i in range(len(qs))]
    return R


def evaluate(ch, config, R, qa, gold, lax):
    stems, toks = ch.stem.values, ch.tokens.values
    summ, perq = [], []
    for name, rl in R.items():
        for G, gname in ((gold, "estricto"), (lax, "laxo")):
            H = defaultdict(list)
            for i, qd in enumerate(qa):
                g = G.get(qd["id"])
                if not g:
                    continue
                rd = [stems[c] for c in rl[i]]
                first = next((r for r, s in enumerate(rd) if s in g), None)
                udocs = list(dict.fromkeys(rd))
                dfirst = next((r for r, s in enumerate(udocs) if s in g), None)
                used = n_fit = 0
                for c in rl[i]:
                    if used + toks[c] > an.CONTEXT_BUDGET:
                        break
                    used += toks[c]; n_fit += 1
                share = float(np.mean([s in g for s in rd[:n_fit]])) if n_fit else 0.0
                H["mrr"].append(1 / (first + 1) if first is not None else 0)
                H["hit@1"].append(first == 0)
                H["hit@10"].append(first is not None and first < 10)
                H["doc_mrr"].append(1 / (dfirst + 1) if dfirst is not None else 0)
                for k in (1, 3, 5):
                    H[f"doc_hit@{k}"].append(dfirst is not None and dfirst < k)
                H["hit@budget"].append(first is not None and first < n_fit)
                H["share"].append(share)
                H["n_ctx"].append(n_fit)
                if gname == "estricto":
                    perq.append(dict(config=config, method=name, qid=qd["id"], domain=qd["domain"],
                                     first_chunk=first, first_doc=dfirst, share=round(share, 2),
                                     top3_docs="|".join(udocs[:3])))
            summ.append(dict(config=config, method=name, gold=gname, n_q=len(H["mrr"]),
                             **{k: round(float(np.mean(v)), 3) for k, v in H.items()}))
    return summ, perq


def chunk_summary(ch, config):
    return dict(config=config, chunks=len(ch), **{f"chunks_{k}": v for k, v in ch.domain.value_counts().items()},
                tok_med=int(ch.emb_tokens.median()), tok_p90=int(ch.emb_tokens.quantile(.9)),
                tok_max=int(ch.emb_tokens.max()),
                trunc256=round(float((ch.emb_tokens > 256).mean()), 3),
                trunc512=round(float((ch.emb_tokens > 512).mean()), 3),
                refs_chunks=round(float((ch.ctype == "references").mean()), 3),
                table_chunks=round(float((ch.ctype == "table").mean() if "kind" not in ch or config == "base" or config == "clean_char"
                                         else (ch.kind == "table").mean()), 3),
                ctx_chunks=round(an.CONTEXT_BUDGET / ch.tokens.median()))


def write_report(clean_stats, chunk_rows, summ, perq):
    S = pd.DataFrame(summ)
    L = ["# Variante «texto limpio» frente al baseline\n",
         "## Limpieza\n",
         f"- Caracteres: {clean_stats['chars_before']:,} → {clean_stats['chars_after']:,} "
         f"({1 - clean_stats['chars_after'] / clean_stats['chars_before']:.1%} eliminado)",
         f"- Docs con portada IOP/Aalborg quitada: {clean_stats['covers']}",
         f"- Docs que pierden >40 % del texto (revisar): {clean_stats['heavy']}",
         f"- Docs donde no se quitó nada de bibliografía: {clean_stats['no_refs_removed']}\n",
         "## Chunks\n", pd.DataFrame(chunk_rows).to_markdown(index=False) + "\n"]
    for gname in ("estricto", "laxo"):
        cols = ["config", "method", "doc_mrr", "doc_hit@1", "doc_hit@3", "doc_hit@5", "mrr", "hit@10",
                "hit@budget", "share", "n_ctx"]
        L += [f"## Retrieval (gold {gname}, n_q={S.n_q.iloc[0]})\n",
              S[S.gold == gname][cols].sort_values(["doc_mrr", "share"], ascending=False).to_markdown(index=False) + "\n"]
    P = pd.DataFrame(perq)
    piv = P.pivot_table(index=["qid", "domain"], columns=["config", "method"], values="first_doc").astype("Int64")
    L += ["## Rango del primer documento gold por pregunta (0 = primero)\n", piv.to_markdown() + "\n"]
    (OUT / "clean_report.md").write_text("\n".join(L), encoding="utf-8")
    S.to_csv(OUT / "clean_retrieval_eval.csv", index=False)
    P.to_csv(OUT / "clean_retrieval_per_question.csv", index=False)
    pd.DataFrame(chunk_rows).to_csv(OUT / "clean_chunk_stats.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base,clean_char,clean_tok256,clean_tok512")
    ap.add_argument("--models", default="minilm,bge")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    mtok = AutoTokenizer.from_pretrained(an.MODELS["minilm"]["path"])
    docs, man = an.load_corpus("docling")
    covers, heavy, norefs = [], [], []
    for d in docs:
        d["clean"] = clean_markdown(d["text"])
        if re.search(r"you may also like", d["text"][:6000], re.I) and not re.search(r"you may also like", d["clean"], re.I):
            covers.append(d["stem"])
        if len(d["clean"]) < 0.6 * len(d["text"]):
            heavy.append((d["stem"], round(len(d["clean"]) / len(d["text"]), 2)))
        if an.find_references_start(d["text"]) and re.search(r"^#{0,3}\s*references\s*$", d["clean"], re.I | re.M):
            norefs.append(d["stem"])
    (CACHE / "clean_md").mkdir(exist_ok=True)
    for d in docs:
        (CACHE / "clean_md" / f"{d['stem']}.md").write_text(d["clean"], encoding="utf-8")
    cs = dict(chars_before=sum(len(d["text"]) for d in docs), chars_after=sum(len(d["clean"]) for d in docs),
              covers=len(covers), heavy=heavy, no_refs_removed=norefs)

    qa = json.loads(an.QA.read_text(encoding="utf-8"))
    qs = [q["question"] for q in qa]
    base_ch = build_chunks(docs, "base", mtok)
    gold, lax = load_gold(docs, man, base_ch, np.load(CACHE / "emb_minilm.npy"))
    want = [m for m in a.models.split(",")]

    # primero todo lo de MiniLM (rápido), después bge
    plan = [(c, [m for m in CONFIG_MODELS[c] if m in want]) for c in a.configs.split(",")]
    plan = [(c, ms) for c, ms in plan if ms]
    stages = [(c, [m for m in ms if m == "minilm"]) for c, ms in plan] + \
             [(c, [m for m in ms if m != "minilm"]) for c, ms in plan]
    summ, perq, chunk_rows, built = [], [], [], {}
    for c, ms in stages:
        if c not in built:
            built[c] = base_ch if c == "base" else build_chunks(docs, c, mtok)
            built[c].drop(columns=["emb_text"]).assign(prefix_text=built[c].emb_text.str.split("\n").str[0]) \
                .to_parquet(OUT / f"clean_chunks_{c}.parquet")
            chunk_rows.append(chunk_summary(built[c], c))
            print(f"[{c}] {len(built[c])} chunks", flush=True)
        R = rankings_for(built[c], c, ms, qs)
        s, p = evaluate(built[c], c, R, qa, gold, lax)
        # no duplicar bm25 cuando la variante se evalúa en dos etapas
        done = {(r["config"], r["method"], r["gold"]) for r in summ}
        summ += [r for r in s if (r["config"], r["method"], r["gold"]) not in done]
        donep = {(r["config"], r["method"], r["qid"]) for r in perq}
        perq += [r for r in p if (r["config"], r["method"], r["qid"]) not in donep]
        write_report(cs, chunk_rows, summ, perq)
        print(f"[{c}] evaluado con {ms or 'solo bm25'}", flush=True)
    print((OUT / "clean_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
