"""
Paso 8 — «¿Está el dato en el contexto?» para las preguntas de DONES.

Para cada pregunta hay uno o varios grupos de expresiones regulares con el dato clave de la
respuesta (todas deben aparecer en un mismo chunk). Se importa 03_rag/main.py, se construye su
índice (RAG_MD_CACHE / RAG_EMB_CACHE) y se mide, con la primera fase (sin rerank: no hay Olmo):
  - in_corpus: algún chunk del índice contiene el dato (si no, el chunking o la extracción lo rompen)
  - rank: posición del primer chunk con el dato en el orden de la primera fase
  - frag@<ctx>: número de fragmento en el contexto de build_context con <ctx> tokens (None = fuera)

Preguntas extra (sintéticas) en facts_dones.json si existe: [{"id", "question", "facts": [[regex,...]]}].

Uso: python 08_fact_eval.py [--ctx 10000,16000,24000]
Escribe out/fact_eval.md
"""

import argparse
import importlib.util
import json
import os
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
os.environ.setdefault("RAG_MD_CACHE", str(HERE / "cache" / "docling_md"))
os.environ.setdefault("RAG_EMB_CACHE", str(HERE / "cache"))
_m = importlib.util.spec_from_file_location("rag", HERE.parent.parent / "03_rag" / "main.py")
rag = importlib.util.module_from_spec(_m); _m.loader.exec_module(rag)

PDFS = HERE.parent / "pdfs"
QA = HERE.parent.parent / "sample" / "sample_qa.json"
BGE = "BAAI/bge-base-en-v1.5"
GEN_TOK = "allenai/OLMo-2-0425-1B-Instruct"   # tokenizador parecido al de Olmo-3 (dolma2)

# id -> lista de alternativas; cada alternativa = regex que deben estar TODAS en el chunk
FACTS = {
    1: [[r"energy deposit"]],
    2: [[r"intercept|invasive|destructive"]],
    3: [[r"half-?life\s*(of\s*)?53\.2|53\.2\s*d"]],
    5: [[r"FISPACT"]],
    6: [[r"Shell side mass flow.{0,20}49\.7"]],
    7: [[r"itrogen", r"off-?line"], [r"itrogen hot trap"]],
    8: [[r"2\.015"]],
    9: [[r"137", r"111", r"40\.5"]],
    10: [[r"10 [µμ]Sv h-1", r"100 mSv h-1"]],
}
# Q4 se omite: la respuesta está en una figura.


_TR = str.maketrans({"−": "-", "–": "-", "·": ".", "⋅": ".", "⩽": "<=", "◦": "°",
                     "µ": "μ", " ": " ", " ": " ", " ": " "})


def has(text, alts):
    text = re.sub(r"\s+", " ", text.translate(_TR))      # PyMuPDF keeps − · ◦ and table cells on separate lines
    return any(all(re.search(p, text, re.I | re.S) for p in alt) for alt in alts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="10000,16000,24000")
    ap.add_argument("--pymupdf", action="store_true", help="index built with USE_DOCLING=False")
    a = ap.parse_args()
    rag.USE_DOCLING = not a.pymupdf
    ctxs = [int(x) for x in a.ctx.split(",")]

    qa = json.loads(QA.read_text(encoding="utf-8"))
    items = [dict(id=q["id"], question=q["question"], facts=FACTS[q["id"]], src="sample")
             for q in qa if q["id"] in FACTS]
    extra = HERE / "facts_dones.json"
    if extra.exists():
        for q in json.loads(extra.read_text(encoding="utf-8")):
            items.append(dict(q, src="synthetic"))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEN_TOK)
    # misma cadena que 07_main_eval: la caché de embeddings lleva la ruta en el hash
    index = rag.build_index(str(PDFS), embed_model_path=BGE)
    ch = index.chunks
    hit = [[has(c["text"], it["facts"]) for c in ch] for it in items]

    rows = []
    for it, h in zip(items, hit):
        order = index.first_stage(it["question"])
        rank = next((r + 1 for r, c in enumerate(order) if h[c]), None)
        row = dict(id=it["id"], src=it["src"], in_corpus=sum(h), rank=rank,
                   doc=ch[order[rank - 1]]["doc"] if rank else "")
        for n in ctxs:
            ctx = rag.build_context(order, index, tok, max_tokens=n)
            frags = re.split(r"\[Fragment \d+\] ", ctx)[1:]
            row[f"frag@{n}"] = next((k + 1 for k, f in enumerate(frags) if has(f, it["facts"])), None)
            row[f"nfrag@{n}"] = len(frags)
        rows.append(row)
    D = pd.DataFrame(rows)
    L = ["# ¿Está el dato en el contexto? (primera fase de 03_rag/main.py, sin rerank)\n",
         D.to_markdown(index=False) + "\n", "## Resumen\n"]
    for src, g in D.groupby("src"):
        L.append(f"- {src}: {len(g)} preguntas, dato en el corpus {int((g.in_corpus > 0).sum())}, "
                 + ", ".join(f"en contexto@{n} {int(g[f'frag@{n}'].notna().sum())}" for n in ctxs)
                 + f", en top-5 chunks {int((g['rank'] <= 5).sum())}")
    (HERE / "out" / f"fact_eval{'_pymupdf' if a.pymupdf else ''}.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
