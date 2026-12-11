"""Paso 15 — Métrica fact-in-context: ¿llega el dato clave al generador?

Para cada variante lee out/e2e/<v>.jsonl (campo `ctx`, que guarda 10_e2e_eval.py) y comprueba la frase clave
de fact_keys.json (ejemplo + ampliado) o los `facts` de facts_dones.json (sintéticas). Si existe el juicio de
13_judge.py, cruza las dos cosas y separa los fallos en «búsqueda» (el dato no llega) y «generación» (llega y
la respuesta falla). Determinista: sin juez ni API.

Uso: python 15_fact_ctx.py e3_filt [otras...] [--judge google/gemini-3.7-flash] [--list]
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").replace(" ", " ").replace(" ", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s)


def load_keys():
    fk = json.loads((HERE / "fact_keys.json").read_text(encoding="utf-8"))
    keys = {int(k): v for k, v in fk["keys"].items()}
    for q in json.loads((HERE / "facts_dones.json").read_text(encoding="utf-8")):
        keys[q["id"]] = [[p for p in grp] for grp in q["facts"]]   # list of groups, each a list of alternatives
    skip = {i: "no_doc" for i in fk["no_doc"]} | {i: "figure" for i in fk["figure"]}
    return keys, skip


def hit(ctx, groups):
    c = norm(ctx)
    for g in groups:
        alts = g if isinstance(g, list) else [g]
        if not any(re.search(p, c, re.I | re.S) for p in alts):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--judge", default="google/gemini-3.7-flash")
    ap.add_argument("--list", action="store_true", help="lista las preguntas por celda")
    a = ap.parse_args()
    keys, skip = load_keys()
    print("| variante | conjunto | n | dato en contexto | acierto con dato | acierto sin dato | fallos búsqueda | fallos generación |")
    print("|---|---|---|---|---|---|---|---|")
    for v in a.variants:
        rows = [json.loads(l) for l in (HERE / "out/e2e" / f"{v}.jsonl").open(encoding="utf-8")]
        if not any("ctx" in r for r in rows):
            print(f"| {v} | — sin `ctx`: regenerar con la versión actual de 10_e2e_eval.py | | | | | | |")
            continue
        jf = HERE / "out/judge" / a.judge.replace("/", "_") / f"{v}.jsonl"
        J = {}
        if jf.exists():
            J = {str(r["id"]): r for r in map(json.loads, jf.open(encoding="utf-8"))}
        for src in ("sample", "extended", "synthetic"):
            cell = {"in_ok": [], "in_ko": [], "out_ok": [], "out_ko": [], "in_na": [], "out_na": []}
            n = 0
            for r in rows:
                if r["src"] != src or r["id"] in skip or r["id"] not in keys:
                    continue
                n += 1
                h = hit(r.get("ctx", ""), keys[r["id"]])
                if src == "synthetic":
                    ok = r.get("auto_ok")
                else:
                    j = J.get(str(r["id"]))
                    ok = None if j is None else sum(j["votes"]) * 2 > len(j["votes"])
                tag = ("in_" if h else "out_") + ("na" if ok is None else ("ok" if ok else "ko"))
                cell[tag].append(r["id"])
            if not n:
                continue
            nin = len(cell["in_ok"]) + len(cell["in_ko"]) + len(cell["in_na"])
            pct = lambda x, d: f"{len(x)}/{d}" if d else "—"
            print(f"| {v} | {src} | {n} | {nin}/{n} | {pct(cell['in_ok'], len(cell['in_ok']) + len(cell['in_ko']))} "
                  f"| {pct(cell['out_ok'], len(cell['out_ok']) + len(cell['out_ko']))} "
                  f"| {len(cell['out_ko'])} | {len(cell['in_ko'])} |")
            if a.list:
                for t in ("out_ko", "in_ko", "out_ok"):
                    if cell[t]:
                        print(f"|  | {t} | {' '.join(map(str, cell[t]))} | | | | | |")
    print(f"\nExcluidas: {sorted(skip)} (no_doc / figure). Juez: {a.judge} (voto mayoritario); sintéticas: auto_ok.")


if __name__ == "__main__":
    main()
