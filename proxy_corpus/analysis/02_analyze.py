"""
Paso 2 — Análisis semántico y estructural del corpus para diseñar el RAG.

Lee el texto cacheado por 01_extract.py (Docling si existe, si no PyMuPDF),
reproduce el chunking de 02_rag/main.py y genera en out/:

  A. inventory.csv, near_duplicates.csv, coverage.csv       (inventario/calidad)
  B. chunks.parquet, chunk_stats.csv, chunk_tokens.png       (chunks vs embedder)
  C. doc_similarity.png, umap_chunks.png, topics.csv, hubs.csv  (mapa semántico)
  D. lexicon.csv                                             (léxico para híbrida)
  E. retrieval_eval.csv, retrieval_per_question.csv          (25 preguntas de ejemplo)
  report.md                                                  (resumen numérico)

Uso: python 02_analyze.py [--source docling|pymupdf] [--models minilm,bge]
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
CACHE = HERE / "cache"
OUT = HERE / "out"
PDF_DIR = HERE.parent / "pdfs"
MANIFEST = HERE.parent / "layer_a_manifest.csv"
QA = ROOT / "sample" / "sample_qa.json"

CHUNK_SIZE, CHUNK_OVERLAP = 800, 150      # igual que 02_rag/main.py
CONTEXT_BUDGET = 10_000                    # tokens de contexto del baseline
MODELS = {
    "minilm": dict(path="sentence-transformers/all-MiniLM-L6-v2", qprefix="", dprefix=""),
    "bge": dict(path="BAAI/bge-base-en-v1.5",
                qprefix="Represent this sentence for searching relevant passages: ", dprefix=""),
}
# Archivos cuyo doc_id del manifest no coincide con el nombre del fichero
FILE_ALIASES = {"winstat": "preprints202511.0197.v1"}
# Gold adicional: PDFs de MANUAL_DOWNLOADS.md (guardados con nombre de autor,
# no están en el manifest) que ese fichero marca como fuente de preguntas.
EXTRA_GOLD = {1: ["Knaster_2017_Nucl._Fusion_57_102016"], 4: ["Qiu_2025_Nucl._Fusion_65_122013"],
              5: ["Qiu_2025_Nucl._Fusion_65_122013"], 9: ["Luque_2025_Nucl._Fusion_65_122002"],
              10: ["Arranz_2025_Nucl._Fusion_65_122012"]}

DONES_KW = re.compile(r"\b(ifmif|dones|eveda|lipac|deuteron|lithium|neutron|fusion|irradiation|"
                      r"hebt|rfq|beam|target|activation|tritium|fispact|mcnp|dpa)\b", re.I)
STOP = set("""a an the of and or in on to for with by from as at is are was were be been this that these those
it its we our their they not no can may also which such than then there here into over under between
using use used based both each other more most all any one two three al et fig figure table eq""".split())


# ───────────────────────────── utilidades ─────────────────────────────

def chunk_markdown(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Copia literal de _chunk_markdown de 02_rag/main.py."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > chunk_size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


def bm25_tok(s):
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", s.lower()) if t not in STOP]


REF_LINE = re.compile(r"(\[\d+\]|^\s*\d+\.\s+[A-Z]|et al\.|doi|arxiv|proceedings|vol\.|pp\.|\(\d{4}\))", re.I | re.M)


def chunk_type(c):
    n = len(c)
    if n < 120:
        return "short"
    lines = [l for l in c.splitlines() if l.strip()]
    if sum(l.count("|") >= 2 for l in lines) >= max(2, len(lines) * 0.4):
        return "table"
    refs = len(REF_LINE.findall(c))
    years = len(re.findall(r"\b(19|20)\d{2}\b", c))
    if refs >= 4 and years >= 3 and refs / max(1, n / 200) > 1.2:
        return "references"
    sym = len(re.findall(r"[=\\^_{}∑∫αβγδλμσθ≤≥±×]", c))
    if sym / n > 0.04:
        return "math"
    alpha = sum(ch.isalpha() for ch in c) / n
    if alpha < 0.55:
        return "noisy/numeric"
    return "prose"


def find_references_start(text):
    m = None
    for m in re.finditer(r"^#{0,3}\s*(references|bibliography|literature cited)\s*$", text, re.I | re.M):
        pass
    return m.start() if m else None


def guess_title(md, meta, manifest_title):
    if manifest_title:
        return manifest_title
    for line in md.splitlines()[:40]:
        s = line.strip("# ").strip()
        if line.startswith("#") and 15 < len(s) < 200 and not re.match(
                r"(abstract|introduction|contents|paper|editorial|special topic|you may also like)|.*open access", s, re.I):
            return s
    t = (meta or {}).get("pdf_title") or ""
    return t if len(t) > 10 else ""


def minhash_sets(texts, n=5):
    from datasketch import MinHash
    sigs = []
    for t in texts:
        words = re.findall(r"\w+", t.lower())
        m = MinHash(num_perm=128)
        for i in range(0, max(1, len(words) - n)):
            m.update(" ".join(words[i:i + n]).encode())
        sigs.append(m)
    return sigs


# ───────────────────────────── carga ─────────────────────────────

def load_corpus(source):
    metas = {}
    for line in (CACHE / "extract_meta.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        metas[Path(m["file"]).stem] = m
    man = pd.read_csv(MANIFEST).fillna("")
    man["stem"] = man["doc_id"].map(lambda d: FILE_ALIASES.get(d, d))
    man_by_stem = man.set_index("stem")

    docs = []
    for pdf in sorted(PDF_DIR.glob("*.pdf")):
        stem = pdf.stem
        md_path = CACHE / "docling_md" / f"{stem}.md"
        txt_path = CACHE / "pymupdf_txt" / f"{stem}.txt"
        used = "docling" if (source == "docling" and md_path.exists()) else "pymupdf"
        text = (md_path if used == "docling" else txt_path).read_text(encoding="utf-8", errors="replace")
        meta = metas.get(stem, {})
        mrow = man_by_stem.loc[stem] if stem in man_by_stem.index else None
        title = guess_title(text, meta, mrow["title"] if mrow is not None else "")
        kw = len(DONES_KW.findall(text)) / max(1, len(text) / 1000)
        domain = (mrow["domain"] if mrow is not None else ("DONES" if kw > 1.5 else "AI"))
        docs.append(dict(stem=stem, text=text, source=used, title=title, domain=domain,
                         dones_kw_per_kchar=round(kw, 2), in_manifest=mrow is not None, **{
                             k: meta.get(k) for k in ["pages", "size_mb", "n_images", "pymupdf_chars", "empty_pages"]}))
    return docs, man


# ───────────────────────────── A. inventario ─────────────────────────────

def section_inventory(docs, man, R):
    rows = []
    for d in docs:
        t = d["text"]
        rs = find_references_start(t)
        rows.append(dict(stem=d["stem"], domain=d["domain"], source=d["source"], title=d["title"][:90],
                         pages=d["pages"], size_mb=d["size_mb"], n_images=d["n_images"],
                         chars=len(t), pymupdf_chars=d["pymupdf_chars"],
                         extract_ratio=round(len(t) / max(1, d["pymupdf_chars"] or 1), 2),
                         chars_per_page=round(len(t) / max(1, d["pages"] or 1)),
                         refs_share=round((len(t) - rs) / len(t), 3) if rs else None,
                         dones_kw_per_kchar=d["dones_kw_per_kchar"], in_manifest=d["in_manifest"]))
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "inventory.csv", index=False)

    sigs = minhash_sets([d["text"] for d in docs])
    dups = []
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            jac = sigs[i].jaccard(sigs[j])
            if jac >= 0.05:
                dups.append(dict(a=docs[i]["stem"], b=docs[j]["stem"], jaccard_5gram=round(jac, 3)))
    dups = pd.DataFrame(dups, columns=["a", "b", "jaccard_5gram"]).sort_values("jaccard_5gram", ascending=False)
    dups.to_csv(OUT / "near_duplicates.csv", index=False)

    present = {d["stem"] for d in docs}
    cov = man[["doc_id", "stem", "sample_qids", "domain"]].copy()
    cov["present"] = cov["stem"].isin(present)
    cov.to_csv(OUT / "coverage.csv", index=False)

    R.append("## A. Inventario y calidad de extracción\n")
    R.append(f"- Documentos: {len(docs)} ({inv.domain.value_counts().to_dict()}); fuente texto: {inv.source.value_counts().to_dict()}")
    R.append(f"- Páginas totales: {int(inv.pages.sum())}; chars totales: {inv.chars.sum():,}")
    R.append(f"- Chars/página mediana {inv.chars_per_page.median():.0f}; docs con <800 chars/pág: "
             f"{inv[inv.chars_per_page < 800].stem.tolist()}")
    R.append(f"- Ratio Docling/PyMuPDF mediana {inv.extract_ratio.median()}; <0.7: "
             f"{inv[inv.extract_ratio < 0.7][['stem','extract_ratio']].values.tolist()}")
    R.append(f"- Sección de referencias detectada en {inv.refs_share.notna().sum()} docs; peso medio {inv.refs_share.mean():.1%}")
    R.append(f"- Pares casi-duplicados (Jaccard 5-gram ≥0.05): {len(dups)}")
    for _, r in dups.head(15).iterrows():
        R.append(f"  - {r.a} ↔ {r.b}: {r.jaccard_5gram}")
    miss = cov[~cov.present]
    R.append(f"- Manifest: {cov.present.sum()}/{len(cov)} presentes. Faltan: {miss[['doc_id','sample_qids']].values.tolist()}")
    R.append(f"- Docs fuera del manifest: {(~inv.in_manifest).sum()}")
    R.append("")
    return inv, dups


# ───────────────────────────── B. chunks ─────────────────────────────

def section_chunks(docs, R):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS["minilm"]["path"])
    rows = []
    for d in docs:
        for k, c in enumerate(chunk_markdown(d["text"])):
            rows.append(dict(stem=d["stem"], domain=d["domain"], title=d["title"], idx=k, text=c,
                             chars=len(c), ctype=chunk_type(c)))
    ch = pd.DataFrame(rows)
    enc = tok(ch.text.tolist(), add_special_tokens=True, truncation=False)["input_ids"]
    ch["tokens"] = [len(e) for e in enc]
    ch["words"] = ch.text.str.split().str.len()
    ch["tok_per_word"] = ch.tokens / ch.words.clip(lower=1)
    ch.to_parquet(OUT / "chunks.parquet")

    per_doc = ch.groupby("stem").agg(chunks=("idx", "size"), trunc=("tokens", lambda s: (s > 256).mean()),
                                     tok_med=("tokens", "median")).sort_values("chunks", ascending=False)
    per_doc.to_csv(OUT / "chunk_stats.csv")

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for dom, g in ch.groupby("domain"):
        ax[0].hist(g.tokens.clip(upper=600), bins=60, alpha=.6, label=dom)
    ax[0].axvline(256, color="k", ls="--"); ax[0].set_title("Tokens MiniLM por chunk (corte 256)"); ax[0].legend()
    ct = pd.crosstab(ch.domain, ch.ctype, normalize="index")
    ct.plot.barh(stacked=True, ax=ax[1]); ax[1].set_title("Tipo de chunk por dominio")
    fig.tight_layout(); fig.savefig(OUT / "chunk_tokens.png", dpi=120); plt.close(fig)

    R.append("## B. Chunks frente al embedder (all-MiniLM-L6-v2, max_seq_length=256)\n")
    R.append(f"- Chunks totales: {len(ch)}; por dominio {ch.domain.value_counts().to_dict()}")
    R.append(f"- Tokens/chunk: mediana {ch.tokens.median():.0f}, p90 {ch.tokens.quantile(.9):.0f}, max {ch.tokens.max()}")
    R.append(f"- Chunks >256 tokens (truncados silenciosamente): {(ch.tokens > 256).mean():.1%}  "
             f"(por dominio {ch.groupby('domain').tokens.apply(lambda s: round((s > 256).mean(), 3)).to_dict()})")
    tr = ch[ch.tokens > 256]
    if len(tr):
        R.append(f"  - Tokens perdidos en truncados: mediana {(tr.tokens - 256).median():.0f} ({((tr.tokens - 256) / tr.tokens).median():.0%} del chunk)")
    R.append(f"- Tokens/palabra: {ch.groupby('domain').tok_per_word.median().round(2).to_dict()}")
    R.append(f"- Tipos de chunk: {ch.ctype.value_counts(normalize=True).round(3).to_dict()}")
    R.append(f"- Truncados por tipo: {ch.groupby('ctype').tokens.apply(lambda s: round((s > 256).mean(), 2)).to_dict()}")
    R.append(f"- Chunks/doc: mediana {per_doc.chunks.median():.0f}, max {per_doc.chunks.max()} ({per_doc.index[0]}); "
             f"top-10 docs = {per_doc.chunks.head(10).sum() / len(ch):.0%} de los chunks")
    R.append(f"- Chunks que caben en el presupuesto de {CONTEXT_BUDGET} tokens ≈ {CONTEXT_BUDGET / ch.tokens.median():.0f}")
    R.append("")
    return ch


# ───────────────────────────── embeddings ─────────────────────────────

def embed(ch, model_key, with_title=False):
    from sentence_transformers import SentenceTransformer
    cfg = MODELS[model_key]
    tag = f"{model_key}{'_title' if with_title else ''}"
    f = CACHE / f"emb_{tag}.npy"
    if f.exists():
        e = np.load(f)
        if len(e) == len(ch):
            return e
    m = SentenceTransformer(cfg["path"], device="cpu")
    texts = ((ch.title + "\n" + ch.text) if with_title else ch.text).tolist()
    e = m.encode([cfg["dprefix"] + t for t in texts], normalize_embeddings=True, batch_size=16,
                 show_progress_bar=True).astype(np.float32)
    np.save(f, e)
    return e


def embed_queries(qs, model_key):
    from sentence_transformers import SentenceTransformer
    cfg = MODELS[model_key]
    m = SentenceTransformer(cfg["path"], device="cpu")
    return m.encode([cfg["qprefix"] + q for q in qs], normalize_embeddings=True).astype(np.float32)


# ───────────────────────────── C. mapa semántico ─────────────────────────────

def section_semantic(docs, ch, E, R):
    import matplotlib.pyplot as plt
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import silhouette_score

    mask = ~ch.ctype.isin(["references", "short"]).values
    stems = [d["stem"] for d in docs]
    dom = {d["stem"]: d["domain"] for d in docs}

    # centroides de documento y matriz de similitud
    C = np.stack([E[(ch.stem.values == s) & mask].mean(0) if ((ch.stem.values == s) & mask).any()
                  else E[ch.stem.values == s].mean(0) for s in stems])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    S = C @ C.T
    order = np.argsort([(dom[s], s) for s in stems], axis=0)[:, 0] if False else \
        sorted(range(len(stems)), key=lambda i: (dom[stems[i]], stems[i]))
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(S[np.ix_(order, order)], cmap="viridis", vmin=0.2, vmax=1)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([stems[i][:22] for i in order], rotation=90, fontsize=5)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([stems[i][:22] for i in order], fontsize=5)
    fig.colorbar(im); ax.set_title("Similitud coseno entre centroides de documento (MiniLM)")
    fig.tight_layout(); fig.savefig(OUT / "doc_similarity.png", dpi=130); plt.close(fig)

    nn = []
    for i, s in enumerate(stems):
        j = [k for k in np.argsort(-S[i]) if k != i][:3]
        nn.append(dict(stem=s, domain=dom[s], nn1=stems[j[0]], sim1=round(S[i, j[0]], 3),
                       nn2=stems[j[1]], sim2=round(S[i, j[1]], 3), nn3=stems[j[2]], sim3=round(S[i, j[2]], 3)))
    nn = pd.DataFrame(nn).sort_values("sim1", ascending=False)
    nn.to_csv(OUT / "doc_neighbors.csv", index=False)

    labels_dom = ch.domain.values[mask]
    idx = np.random.RandomState(0).choice(mask.sum(), min(6000, mask.sum()), replace=False)
    sil = silhouette_score(E[mask][idx], labels_dom[idx], metric="cosine")

    # temas: KMeans sobre chunks (sin refs) + términos c-TF-IDF
    K = 24
    km = KMeans(K, n_init=4, random_state=0).fit(E[mask])
    sub = ch[mask].copy(); sub["topic"] = km.labels_
    cv = CountVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b", min_df=3, max_df=0.5)
    X = cv.fit_transform(sub.groupby("topic").text.apply(" ".join))
    tf = X.toarray().astype(float); tf /= tf.sum(1, keepdims=True)
    idf = np.log(1 + tf.mean(0).sum() / tf.mean(0).clip(1e-12) / K)
    voc = np.array(cv.get_feature_names_out())
    topics = []
    for t in range(K):
        g = sub[sub.topic == t]
        top = voc[np.argsort(-(tf[t] * idf))[:10]]
        topics.append(dict(topic=t, n_chunks=len(g), domain_mix=g.domain.value_counts(normalize=True).round(2).to_dict(),
                           n_docs=g.stem.nunique(), top_docs=g.stem.value_counts().head(4).to_dict(),
                           terms=", ".join(top)))
    topics = pd.DataFrame(topics).sort_values("n_chunks", ascending=False)
    topics.to_csv(OUT / "topics.csv", index=False)

    # UMAP de chunks
    try:
        import umap
        U = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(E[mask])
        fig, ax = plt.subplots(1, 2, figsize=(16, 7))
        for d_, c_ in [("AI", "tab:blue"), ("DONES", "tab:red")]:
            m_ = labels_dom == d_
            ax[0].scatter(U[m_, 0], U[m_, 1], s=2, c=c_, alpha=.4, label=d_)
        ax[0].legend(markerscale=6); ax[0].set_title("Chunks (UMAP) por dominio")
        ax[1].scatter(U[:, 0], U[:, 1], s=2, c=km.labels_, cmap="tab20", alpha=.5)
        for t in range(K):
            p = U[km.labels_ == t].mean(0)
            ax[1].text(p[0], p[1], str(t), fontsize=9, weight="bold")
        ax[1].set_title("Chunks (UMAP) por tema KMeans (ver topics.csv)")
        fig.tight_layout(); fig.savefig(OUT / "umap_chunks.png", dpi=120); plt.close(fig)
    except Exception as e:
        print("UMAP falló:", e)

    # hubness: k-ocurrencia en el grafo 10-NN (todos los chunks)
    k = 10
    Nk = np.zeros(len(E), int)
    for s in range(0, len(E), 2048):
        sims = E[s:s + 2048] @ E.T
        for r in range(sims.shape[0]):
            sims[r, s + r] = -1
        nbr = np.argpartition(-sims, k, axis=1)[:, :k]
        np.add.at(Nk, nbr.ravel(), 1)
    from scipy.stats import skew
    ch["k_occ"] = Nk
    hubs = ch.sort_values("k_occ", ascending=False).head(40)[["stem", "ctype", "k_occ", "tokens", "text"]]
    hubs["text"] = hubs.text.str.slice(0, 160).str.replace("\n", " ")
    hubs.to_csv(OUT / "hubs.csv", index=False)

    dense_pairs = (S[np.triu_indices(len(S), 1)])
    R.append("## C. Mapa semántico (MiniLM)\n")
    R.append(f"- Silhouette (coseno) dominio AI vs DONES sobre chunks: {sil:.3f}")
    R.append(f"- Similitud entre centroides: mediana global {np.median(dense_pairs):.3f}; "
             f"intra-DONES {np.median([S[i, j] for i in range(len(stems)) for j in range(i + 1, len(stems)) if dom[stems[i]] == dom[stems[j]] == 'DONES']):.3f}; "
             f"intra-AI {np.median([S[i, j] for i in range(len(stems)) for j in range(i + 1, len(stems)) if dom[stems[i]] == dom[stems[j]] == 'AI']):.3f}")
    R.append("- Vecinos más cercanos de documento (top 12):")
    for _, r in nn.head(12).iterrows():
        R.append(f"  - {r.stem} → {r.nn1} ({r.sim1}), {r.nn2} ({r.sim2})")
    R.append(f"- Docs con dominio cruzado en su vecino 1: "
             f"{[(r.stem, r.nn1) for _, r in nn.iterrows() if dom[r.nn1] != r.domain]}")
    R.append(f"- Hubness: k-ocurrencia (k=10) skewness {skew(Nk):.2f}; max {Nk.max()}; "
             f"chunks con N10=0 (nunca vecinos): {(Nk == 0).mean():.1%}")
    R.append(f"- Tipo de los 100 mayores hubs: {ch.sort_values('k_occ', ascending=False).head(100).ctype.value_counts().to_dict()}")
    R.append(f"\nTemas (KMeans K={K}, sin referencias):")
    for _, r in topics.iterrows():
        R.append(f"  - T{r.topic} [{r.n_chunks} chunks, {r.n_docs} docs, {r.domain_mix}] {r.terms}")
    R.append("")
    return C


# ───────────────────────────── D. léxico ─────────────────────────────

def section_lexicon(ch, R):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS["minilm"]["path"])
    acr = defaultdict(Counter)
    for dom_, g in ch.groupby("domain"):
        for t in g.text:
            acr[dom_].update(re.findall(r"\b[A-Z][A-Za-z]*[A-Z][A-Za-z0-9\-]*\b", t))
    rows = []
    for dom_, c in acr.items():
        for term, n in c.most_common(80):
            pieces = tok.tokenize(term)
            rows.append(dict(domain=dom_, term=term, freq=n, wordpieces=len(pieces), pieces=" ".join(pieces)))
    lex = pd.DataFrame(rows)
    lex.to_csv(OUT / "lexicon.csv", index=False)
    num = ch.text.str.count(r"\d+(?:\.\d+)?").groupby(ch.domain).sum() / ch.words.groupby(ch.domain).sum()
    units = ch.text.str.count(r"\b\d+(?:\.\d+)?\s*(?:MeV|keV|mA|MW|kW|K|°C|m3|m³|kg|dpa|Bq|Sv|mm|cm|m/s|bar|Pa|MHz|s|h|d)\b")
    R.append("## D. Léxico (para la parte BM25 de la búsqueda híbrida)\n")
    for dom_ in acr:
        top = lex[lex.domain == dom_].head(25)
        R.append(f"- Siglas/CamelCase frecuentes {dom_}: " +
                 ", ".join(f"{r.term}({r.wordpieces})" for _, r in top.iterrows()))
    R.append(f"- Fracción de siglas top-80 que MiniLM parte en ≥3 piezas: "
             f"{lex.groupby('domain').wordpieces.apply(lambda s: round((s >= 3).mean(), 2)).to_dict()}")
    R.append(f"- Números por palabra: {num.round(3).to_dict()}")
    R.append(f"- Chunks con valores con unidades: {(units > 0).groupby(ch.domain).mean().round(3).to_dict()}")
    R.append("")


# ───────────────────────────── E. evaluación retrieval ─────────────────────────────

def rrf(rank_lists, k=60):
    sc = defaultdict(float)
    for rl in rank_lists:
        for r, i in enumerate(rl):
            sc[i] += 1 / (k + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]


def section_retrieval(docs, man, ch, C, model_keys, R):
    from rank_bm25 import BM25Okapi
    qa = json.loads(QA.read_text(encoding="utf-8"))
    present = {d["stem"] for d in docs}
    gold = defaultdict(set)
    for _, r in man.iterrows():
        for q in str(r.sample_qids).split("|"):
            if q.strip().isdigit() and r.stem in present:
                gold[int(q)].add(r.stem)
    for q, extra in EXTRA_GOLD.items():
        gold[q].update(e for e in extra if e in present)
    # gold "laxo": añade versiones hermanas del doc gold (p.ej. paper de congreso
    # vs versión de revista), detectadas por similitud de centroides >= 0.88
    dstems = [d["stem"] for d in docs]
    gold_lax = {q: set(g) for q, g in gold.items()}
    for q, g in gold.items():
        for s in g:
            i = dstems.index(s)
            for j in np.where(C[i] @ C.T >= 0.88)[0]:
                gold_lax[q].add(dstems[j])

    stems = ch.stem.values
    toks = ch.tokens.values
    keep = ~ch.ctype.isin(["references"]).values
    texts_title = (ch.title + "\n" + ch.text).tolist()
    bm = BM25Okapi([bm25_tok(t) for t in ch.text])
    bm_t = BM25Okapi([bm25_tok(t) for t in texts_title])

    qs = [q["question"] for q in qa]
    rankings = {}
    for i, q in enumerate(qs):
        rankings.setdefault("bm25", []).append(list(np.argsort(-bm.get_scores(bm25_tok(q)))[:400]))
        rankings.setdefault("bm25+title", []).append(list(np.argsort(-bm_t.get_scores(bm25_tok(q)))[:400]))
    for mk in model_keys:
        for wt in (False, True):
            E = embed(ch, mk, with_title=wt)
            Q = embed_queries(qs, mk)
            name = f"dense_{mk}{'+title' if wt else ''}"
            rankings[name] = [list(np.argsort(-(E @ Q[i]))[:400]) for i in range(len(qs))]
        rankings[f"hybrid_{mk}"] = [rrf([rankings[f"dense_{mk}"][i], rankings["bm25"][i]]) for i in range(len(qs))]
        rankings[f"hybrid_{mk}+title"] = [rrf([rankings[f"dense_{mk}+title"][i], rankings["bm25+title"][i]])
                                          for i in range(len(qs))]
        rankings[f"hybrid_{mk}+title-refs"] = [[c for c in r if keep[c]] for r in rankings[f"hybrid_{mk}+title"]]

    # reranker cross-encoder sobre el top-50 del mejor híbrido disponible
    try:
        from sentence_transformers import CrossEncoder
        base_name = f"hybrid_{model_keys[-1]}+title-refs"
        ce = CrossEncoder("BAAI/bge-reranker-base", device="cpu", max_length=512)
        rer = []
        for i, q in enumerate(qs):
            cand = rankings[base_name][i][:50]
            sc = ce.predict([(q, texts_title[c]) for c in cand], batch_size=8)
            rer.append([cand[j] for j in np.argsort(-np.asarray(sc))] + rankings[base_name][i][50:])
        rankings[base_name + "+rerank"] = rer
    except Exception as e:
        print("reranker falló:", e)

    per_q, summ = [], []
    for name, rl in [(n, r) for n, r in rankings.items()] + [(n + " [gold laxo]", r) for n, r in rankings.items()]:
        hits = defaultdict(list)
        G = gold_lax if name.endswith("[gold laxo]") else gold
        for i, qd in enumerate(qa):
            g = G.get(qd["id"])
            if not g:
                continue
            ranked_docs = [stems[c] for c in rl[i]]
            first = next((r for r, s in enumerate(ranked_docs) if s in g), None)
            # chunks que caben en el presupuesto de contexto del baseline
            used, n_fit = 0, 0
            for c in rl[i]:
                if used + toks[c] > CONTEXT_BUDGET: break
                used += toks[c]; n_fit += 1
            in_budget = first is not None and first < n_fit
            gold_share = np.mean([s in g for s in ranked_docs[:n_fit]]) if n_fit else 0
            hits["mrr"].append(1 / (first + 1) if first is not None else 0)
            for k in (1, 5, 10, 20):
                hits[f"hit@{k}"].append(first is not None and first < k)
            hits["hit@budget"].append(in_budget)
            hits["gold_share_in_ctx"].append(gold_share)
            per_q.append(dict(method=name, qid=qd["id"], domain=qd["domain"], qtype=qd.get("question_type"),
                              gold="|".join(sorted(g)), first_gold_rank=first, in_budget=in_budget,
                              gold_share_in_ctx=round(gold_share, 2),
                              top3_docs="|".join(dict.fromkeys(ranked_docs[:10]).__iter__().__next__() and
                                                 list(dict.fromkeys(ranked_docs[:10]))[:3])))
        summ.append(dict(method=name, n_q=len(hits["mrr"]), **{k: round(float(np.mean(v)), 3) for k, v in hits.items()}))
    summ = pd.DataFrame(summ)
    per_q = pd.DataFrame(per_q)
    summ.to_csv(OUT / "retrieval_eval.csv", index=False)
    per_q.to_csv(OUT / "retrieval_per_question.csv", index=False)

    by_dom = per_q.groupby(["method", "domain"]).apply(
        lambda g: pd.Series(dict(hit10=g.first_gold_rank.lt(10).mean(), budget=g.in_budget.mean())),
        include_groups=False).round(2)
    by_dom.to_csv(OUT / "retrieval_by_domain.csv")

    R.append("## E. Retrieval sobre las preguntas de ejemplo (gold = doc del manifest)\n")
    R.append(f"- Preguntas con gold presente en el corpus: {len(gold)}/{len(qa)}; "
             f"sin gold: {[q['id'] for q in qa if q['id'] not in gold]}")
    R.append("\n" + summ.to_markdown(index=False) + "\n")
    R.append("Por dominio (hit@10 / gold dentro del presupuesto de contexto):\n")
    R.append(by_dom.unstack().to_markdown() + "\n")
    R.append("Versiones hermanas añadidas al gold laxo: " + str({q: sorted(gold_lax[q] - gold[q]) for q in gold if gold_lax[q] - gold[q]}))
    base = per_q[per_q.method == "dense_minilm"].set_index("qid")
    R.append("Detalle baseline dense_minilm (rank del primer chunk gold, top-3 docs):")
    for qid, r in base.iterrows():
        R.append(f"  - Q{qid} [{r.domain}/{r.qtype}] gold={r.gold} rank={r.first_gold_rank} top3={r.top3_docs}")
    R.append("")


# ───────────────────────────── main ─────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="docling")
    ap.add_argument("--models", default="minilm,bge")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    R = ["# Análisis del corpus RAG (proxy_corpus)\n"]
    docs, man = load_corpus(a.source)
    inv, dups = section_inventory(docs, man, R)
    ch = section_chunks(docs, R)
    E = embed(ch, "minilm")
    C = section_semantic(docs, ch, E, R)
    section_lexicon(ch, R)
    section_retrieval(docs, man, ch, C, a.models.split(","), R)
    (OUT / "report.md").write_text("\n".join(R), encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    main()
