"""Paso 21 — E12: ¿se clasifica bien el ámbito (IA / DONES) de cada pregunta?

Usa `doc_domains` y `question_is_dones` de main.py (envío 6) con el rerank en caché (0 $).
Mide el ámbito de los documentos frente al manifest y el de las preguntas frente a la etiqueta;
lista los fallos y los votos más ajustados. Escribe out/domain_route.md.
"""
import importlib.util
import csv
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
_q = importlib.util.spec_from_file_location("qe", HERE / "16_query_expand.py")
qe = importlib.util.module_from_spec(_q); _q.loader.exec_module(qe)
e2e, rag = qe.e2e, qe.rag


def main():
    api = e2e.Api("qwen/qwen3-32b", {"provider": {"require_parameters": True}, "reasoning": {"enabled": False}}, "qexp")
    index = rag.build_index(str(e2e.PDFS), embed_model_path=e2e.BGE)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(e2e.TOK)
    e2e.install(api, tok, index)
    fake = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65_536), device="cpu")
    L = ["# E12 · Clasificación del ámbito (21_domain_route.py)\n"]
    dd = rag.doc_domains(index)
    man = {}
    with open(HERE.parent / "layer_a_manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            man[r["doc_id"]] = r["domain"]
    stems = {c["doc"]: c.get("stem", c["doc"]) for c in index.chunks}
    n_dones = sum(dd.values())
    L.append(f"Documentos: {len(dd)}, DONES por densidad: {n_dones}. Muestra de claves de doc: {list(dd)[:3]}\n")
    its = qe.items()
    rows, bad = [], []
    for it in its:
        order, p = rag.rank(it["question"], index, tok, fake, None, rerank=True)
        pred = rag.question_is_dones(it['question'], order, p, index)
        v = rag._state.pop("dones_vote", None)
        truth = it["domain"] == "DONES" if it["domain"] else None
        rows.append((it["id"], it["src"], it["domain"], v, pred))
        if truth is not None and pred != truth:
            bad.append((it["id"], it["src"], it["domain"], v, it["question"][:90]))
    for name, f in [("ejemplo", lambda r: r[1] == "sample"), ("ampliadas", lambda r: r[1] == "extended"),
                    ("sintéticas", lambda r: r[1] == "synthetic"), ("todas", lambda r: True)]:
        sel = [r for r in rows if f(r) and r[2]]
        ok = sum((r[2] == "DONES") == r[4] for r in sel)
        L.append(f"- {name}: {ok}/{len(sel)}")
    L.append("\nFallos: " + (str(bad) if bad else "ninguno"))
    close = sorted(rows, key=lambda r: abs((r[3] if isinstance(r[3], float) else 1) - 0.5))[:8]
    L.append("\nVotos más ajustados (id, src, dominio, voto DONES): " + str([(r[0], r[1], r[2], r[3]) for r in close]))
    (HERE / "out" / "domain_route.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
