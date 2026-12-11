"""Paso 13 — LLM juez automático por API (OpenRouter), estricto, frente a la referencia.

Vuelve a puntuar out/e2e/<variante>.jsonl SIN generar nada. Solo juzga las filas con referencia
(las 25 de ejemplo y las del conjunto ampliado); las sintéticas sin referencia se quedan con su
comprobación automática (control de búsqueda).

- Juez distinto del generador proxy (Qwen3-32B): por defecto google/gemini-3.7-flash.
- R repeticiones por respuesta a temperatura 0.7 -> varianza del juez (la nota de cada repetición
  y el voto mayoritario).
- Nota simulada = (a/35 + d/15)/2 escalada a fracción: 100 * (acc_IA + acc_DONES) / 2.

Uso: python 13_judge.py [variantes...] [--judge M] [--reps 3] [--set sample,extended]
Escribe out/judge/<judge>/<variante>.jsonl y imprime la tabla.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
E2E = HERE / "out" / "e2e"
CACHE = HERE / "cache" / "judge_cache.jsonl"

JUDGE_PROMPT = """You are the grader of a domain-specific question-answering benchmark (scientific papers on AI and on the IFMIF-DONES fusion neutron source). Grade the CANDIDATE answer against the REFERENCE answer.

Mark it CORRECT (1) only if the candidate is correct AND complete with respect to the reference:
- it states the key facts, numbers (with correct units/orders of magnitude) and conclusions of the reference; numbers may be rounded or expressed in equivalent units;
- if the question has several parts, all of them are answered;
- if the reference says the premise of the question is false or the information is not available, the candidate must say so too;
- it does not contradict the reference and does not add wrong claims about the core of the question (e.g. confusing IFMIF, IFMIF/EVEDA and IFMIF-DONES values, or naming a different method).
Extra correct detail is fine. Vague, generic or hedged answers that do not commit to the key point are INCORRECT. Do not reward length or style.

QUESTION:
{q}

REFERENCE:
{ref}

CANDIDATE:
{ans}

Reply with a JSON object only: {{"reason": "<one or two sentences>", "verdict": 0 or 1}}"""


def _key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        return winreg.QueryValueEx(k, "OPENROUTER_API_KEY")[0].strip()


class Judge:
    def __init__(self, model):
        self.model, self.key, self.lock = model, _key(), threading.Lock()
        self.cache, self.cost, self.calls = {}, 0.0, 0
        if CACHE.exists():
            for line in CACHE.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    self.cache[r["k"]] = r["v"]
                except (json.JSONDecodeError, KeyError):
                    pass

    def __call__(self, q, ref, ans, rep):
        body = dict(model=self.model, temperature=0.7, max_tokens=3000, seed=1000 + rep,
                    messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, ans=ans)}])
        if "gemini" in self.model or "gpt-5" in self.model:
            body["reasoning"] = {"effort": "low"}   # gemini-3.7 no deja apagarlo
        k = hashlib.md5(json.dumps(dict(body, rep=rep), sort_keys=True).encode()).hexdigest()
        with self.lock:
            if k in self.cache:
                return self.cache[k]
        body["usage"] = {"include": True}
        for attempt in range(12):
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {self.key}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    out = json.loads(r.read())
                text = out["choices"][0]["message"].get("content") or ""
                m = re.search(r"\{.*\}", text, re.S)
                try:
                    j = json.loads(m.group(0)) if m else {}
                except json.JSONDecodeError:         # LaTeX backslashes in the reason
                    rm = re.search(r'"reason"\s*:\s*"(.*?)"\s*,\s*"verdict', text, re.S)
                    j = dict(reason=rm.group(1) if rm else text[:300])
                if j.get("verdict") not in (0, 1, "0", "1"):
                    vm = re.search(r'"verdict"\s*:\s*"?([01])', text)
                    if not vm:
                        raise RuntimeError(f"unparseable: {text[:200]}")
                    j["verdict"] = vm.group(1)
                v = dict(verdict=int(j["verdict"]), reason=str(j.get("reason", ""))[:400])
                break
            except (OSError, RuntimeError, KeyError, json.JSONDecodeError,
                    __import__('http.client').client.HTTPException) as e:
                if attempt == 11:
                    raise
                rate = getattr(e, "code", None) == 429        # OpenRouter rate limit: wait longer
                time.sleep(120 if rate else min(60, 3 * 2 ** attempt))
        with self.lock:
            self.cache[k] = v
            self.calls += 1
            self.cost += float((out.get("usage") or {}).get("cost") or 0)
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(k=k, v=v), ensure_ascii=False) + "\n")
        return v


def score(rows):
    """rows: dicts with domain and votes (list of 0/1). Returns per-rep scores and majority score."""
    R = len(rows[0]["votes"])
    def sim(sel):
        ia = [r for r in rows if r["domain"] != "DONES"]
        do = [r for r in rows if r["domain"] == "DONES"]
        a, d = sum(sel(r) for r in ia), sum(sel(r) for r in do)
        return a, len(ia), d, len(do), 100 * (a / max(1, len(ia)) + d / max(1, len(do))) / 2
    reps = [sim(lambda r, i=i: r["votes"][i]) for i in range(R)]
    maj = sim(lambda r: int(sum(r["votes"]) * 2 > R))
    return reps, maj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--judge", default="google/gemini-3.7-flash")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--src", default="sample,extended")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    variants = a.variants or sorted(p.stem for p in E2E.glob("*.jsonl"))
    J = Judge(a.judge)
    outdir = HERE / "out" / "judge" / a.judge.replace("/", "_")
    outdir.mkdir(parents=True, exist_ok=True)
    srcs = set(a.src.split(","))
    print(f"Juez {a.judge}, {a.reps} repeticiones\n")
    print("| variante | IA (rep.) | DONES (rep.) | nota simulada (media ± sd) | voto mayoritario |")
    print("|---|---|---|---|---|")
    for v in variants:
        R = [json.loads(l) for l in open(E2E / f"{v}.jsonl", encoding="utf-8")]
        R = [r for r in R if r.get("reference") and r["src"] in srcs]
        if not R:
            continue
        jobs = [(r, i) for r in R for i in range(a.reps)]
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda t: J(t[0]["question"], t[0]["reference"], t[0]["answer"], t[1]), jobs))
        rows = []
        for n, r in enumerate(R):
            jv = res[n * a.reps:(n + 1) * a.reps]
            rows.append(dict(id=r["id"], src=r["src"], domain=r["domain"],
                             votes=[x["verdict"] for x in jv], reasons=[x["reason"] for x in jv]))
        of = outdir / f"{v}.jsonl"
        keep = []                       # rows of other sources (another --src run) are kept, not overwritten
        if of.exists():
            keep = [x for x in map(json.loads, of.open(encoding="utf-8")) if x["src"] not in srcs]
        with of.open("w", encoding="utf-8") as f:
            for x in keep + rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        reps, maj = score(rows)
        notes = [x[4] for x in reps]
        sd = statistics.stdev(notes) if len(notes) > 1 else 0.0
        print(f"| {v} | {', '.join(str(x[0]) for x in reps)} /{reps[0][1]} | "
              f"{', '.join(str(x[2]) for x in reps)} /{reps[0][3]} | {statistics.mean(notes):.1f} ± {sd:.1f} | "
              f"{maj[0]}/{maj[1]} IA, {maj[2]}/{maj[3]} DONES → {maj[4]:.1f} |", flush=True)
    print(f"\nllamadas nuevas {J.calls}, coste ${J.cost:.3f}")


if __name__ == "__main__":
    main()
