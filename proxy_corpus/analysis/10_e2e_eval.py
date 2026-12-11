"""
Paso 10 — Evaluación de extremo a extremo de 03_rag/main.py con un LLM por API (OpenRouter).

Olmo-3.1-32B-Instruct no lo sirve ningún proveedor (2026-11-21), así que se usa un sustituto de
capacidad parecida (por defecto qwen/qwen3-32b sin razonamiento). Sirve para COMPARAR variantes
entre sí, no para predecir la nota de la plataforma.

main.py se usa tal cual (índice, rank, build_context, cálculo, prompts); solo se sustituyen:
  - rag._generate   -> chat completion por la API (mismo SYSTEM_PROMPT, temperatura 0)
  - rag.llm_scores  -> mismo RERANK_PROMPT, max_tokens=1 con logprobs: P(yes) = σ(lse(yes) − lse(no))
  - rag._load       -> índice construido una vez + un «modelo» falso con ventana de 65k
El reloj se fija a 52 s por pregunta (lo que vio el envío 1), así max_new / do_calc se comportan
como en la plataforma. Las llamadas se guardan en cache/api_cache_<variant>.jsonl (por hash del cuerpo); se leen todas.

Uso: python 10_e2e_eval.py --variant envio3 [--set sample,synthetic] [--model qwen/qwen3-32b]
Escribe out/e2e/<variant>.jsonl y out/e2e/<variant>.md
"""

import argparse
import hashlib
import http.client
import importlib.util
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).parent
os.environ.setdefault("RAG_MD_CACHE", str(HERE / "cache" / "docling_md"))
os.environ.setdefault("RAG_EMB_CACHE", str(HERE / "cache"))
_m = importlib.util.spec_from_file_location("rag", HERE.parent.parent / "03_rag" / "main.py")
rag = importlib.util.module_from_spec(_m); _m.loader.exec_module(rag)

PDFS = HERE.parent / "pdfs"
QA = HERE.parent.parent / "sample" / "sample_qa.json"
OUT = HERE / "out" / "e2e"
CACHE_DIR = HERE / "cache"   # api_cache*.jsonl: all are read, each process writes its own
BGE = "BAAI/bge-base-en-v1.5"
TOK = "allenai/OLMo-2-0425-1B-Instruct"     # tokenizador de presupuesto (proxy del de Olmo-3)
GEN_KW = {}                                  # --gen-seed: temperature/seed of the answer generation only
PER_Q_S = 52                                 # segundos por pregunta que veía el envío 1

BASE = dict(USE_TABLE_VIEWS=False, RERANK_TOP=30, USE_CALC=False, USE_PROMPT_HINTS=False, MAX_CONTEXT_TOKENS=10_000, USE_EVIDENCE=False, USE_FILTERED_CONTEXT=False,
            USE_TITLE_ROUTING=False, USE_LONG_ANSWERS=False, USE_REVERSED_CONTEXT=False, USE_PREMISE_CHECK=False, USE_NOTES=False, USE_DOCLING=True,
            USE_QE_KEYWORDS=False, USE_QE_HYDE=False, USE_DOC_FOCUS=False, USE_CONFLICT_RULE=False,
            USE_DOMAIN_ROUTE=False)
VARIANTS = {
    "envio1": dict(BASE),
    "envio2": dict(BASE, USE_CALC=True, USE_PROMPT_HINTS=True, MAX_CONTEXT_TOKENS=16_000),
    "envio3": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50),
    "envio4": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_QE_KEYWORDS=True),
    "e3f_qe": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_QE_KEYWORDS=True),
    "e3_calc": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_CALC=True),
    "e3_hints": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_PROMPT_HINTS=True),
    "e3_16k": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, MAX_CONTEXT_TOKENS=16_000),
    "e3_evid": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_EVIDENCE=True),
    "e3_filt": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True),
    "e3f_route": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_TITLE_ROUTING=True),
    "e3f_long": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_LONG_ANSWERS=True),
    "e3f_rev": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_REVERSED_CONTEXT=True),
    "e3f_prem": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_PREMISE_CHECK=True),
    "e3f_pymu": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_DOCLING=False),
    "e3f_notes": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_FILTERED_CONTEXT=True, USE_NOTES=True),
    "e3_focus": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_DOC_FOCUS=True),   # E9
    "e5_route": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_DOC_FOCUS=True, USE_DOMAIN_ROUTE=True, FOCUS_DOMAIN="DONES"),   # E12 (envío 6)
    "e7_route": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_DOC_FOCUS=True, USE_DOMAIN_ROUTE=True, FOCUS_DOMAIN="AI"),   # E13 (envío 7)
    "e3_focus_conf": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, USE_DOC_FOCUS=True, USE_CONFLICT_RULE=True),   # E11
    "e3_norag": dict(BASE, USE_TABLE_VIEWS=True, RERANK_TOP=50, MAX_CONTEXT_TOKENS=0),
}

# comprobaciones automáticas de las preguntas de ejemplo de DONES (las demás se juzgan a mano)
SAMPLE_CHECKS = {
    3: [r"0\.013[01]|1\.51\d* ?[x×] ?10"], 6: [r"0\.09\d|9\d(\.\d)? ?(l|L|litre|liter|dm)"],
    7: [r"\b(no|not|isn't|doesn't|there is no)\b.{0,120}on-?line|off-?line"], 8: [r"\b2(\.0\d?)? ?%"],
    9: [r"615[ ,.]?88\d|6\.16 ?[x×] ?10"], 10: [r"\b10 ?(µ|μ|u|micro)Sv", r"100 ?mSv"],
}


def _key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        return winreg.QueryValueEx(k, "OPENROUTER_API_KEY")[0].strip()


class Api:
    def __init__(self, model, extra, tag):
        self.model, self.extra, self.key = model, extra, _key()
        self.lock = threading.Lock()
        self.cache = {}
        self.cache_f = CACHE_DIR / f"api_cache_{tag}.jsonl"
        for f in sorted(CACHE_DIR.glob("api_cache*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.cache[r["k"]] = r["v"]
        self.stats = dict(calls=0, cached=0, prompt_tokens=0, completion_tokens=0, cost=0.0)
        self.errors = 0

    def chat(self, messages, **kw):
        body = {**dict(model=self.model, messages=messages, temperature=0), **self.extra, **kw}
        k = hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with self.lock:
            if k in self.cache:
                self.stats["cached"] += 1
                return self.cache[k]
        body["usage"] = {"include": True}
        for attempt in range(8):
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {self.key}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = json.loads(r.read())
                if "choices" not in out:
                    raise RuntimeError(str(out)[:300])
                break
            except (OSError, RuntimeError, http.client.HTTPException, json.JSONDecodeError) as e:
                msg = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
                if attempt == 7:
                    with self.lock:
                        self.errors += 1
                    raise RuntimeError(f"API failed: {msg}")
                time.sleep(min(60, 3 * 2 ** attempt))
        ch = out["choices"][0]
        v = dict(content=ch["message"].get("content") or "", provider=out.get("provider"),
                 usage=out.get("usage") or {},
                 top=[(t["token"], t["logprob"]) for t in
                      (((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or [])])
        with self.lock:
            self.cache[k] = v
            with self.cache_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(k=k, v=v), ensure_ascii=False) + "\n")
            u = v["usage"]
            self.stats["calls"] += 1
            self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
            self.stats["completion_tokens"] += u.get("completion_tokens", 0)
            self.stats["cost"] += float(u.get("cost") or 0)
        return v


def lse(xs):
    if not xs:
        return -30.0
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def install(api, tokenizer, index, rerank_workers=10):
    fake = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65_536), device="cpu")

    def _load(model_id, corpus_dir):
        return tokenizer, fake, index, None

    def _generate(tok, model, user_content, max_new):
        rag._state.setdefault("ctx_log", []).append(user_content)   # what the generator saw (for failure analysis)
        v = api.chat([{"role": "system", "content": rag._system() if hasattr(rag, "_system") else rag.SYSTEM_PROMPT},
                      {"role": "user", "content": user_content}], max_tokens=max_new, **GEN_KW)
        text = re.sub(r"<think>.*?</think>", "", v["content"], flags=re.S).strip()
        u = v["usage"]
        return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

    def llm_scores(tok, model, yes_no, question, chunks):
        def one(c):
            prompt = rag.RERANK_PROMPT.format(q=question, src=c["prefix"],
                                              doc=rag._truncate(tokenizer, c["text"], rag.RERANK_DOC_TOKENS))
            v = api.chat([{"role": "user", "content": prompt}], max_tokens=1, logprobs=True, top_logprobs=20)
            ys = [lp for t, lp in v["top"] if t.strip().lower().strip("\"'.*") == "yes"]
            ns = [lp for t, lp in v["top"] if t.strip().lower().strip("\"'.*") == "no"]
            if not v["top"]:                      # no logprobs from the provider: use the text
                return 1.0 if v["content"].strip().lower().startswith("yes") else 0.0
            return 1 / (1 + math.exp(-(lse(ys) - lse(ns))))
        with ThreadPoolExecutor(rerank_workers) as ex:
            return list(ex.map(one, chunks))

    def _generate_plain(tok, model, prompt, max_new):
        v = api.chat([{"role": "user", "content": prompt}], max_tokens=max_new)
        return re.sub(r"<think>.*?</think>", "", v["content"], flags=re.S).strip()

    rag._load, rag._generate, rag.llm_scores = _load, _generate, llm_scores
    rag._generate_plain = _generate_plain


def norm(s):
    s = re.sub(r"\\[,;: ]", " ", s)
    s = s.replace("\\%", "%").replace(" ", " ").replace(" ", " ").replace("\xa0", " ")
    return re.sub(r"[{}\\$]", "", s)


def check(ans, pats):
    a = norm(ans)
    return all(re.search(p, a, re.I | re.S) for p in pats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--set", default="sample,synthetic,extended")
    ap.add_argument("--model", default="qwen/qwen3-32b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="drop non-discriminating questions: extended AI (saturated) and 17, 18, 21 (no document)")
    ap.add_argument("--gen-seed", type=int, default=None, help="generation at T=0.7 with this seed; output <variant>_s<seed>.jsonl")
    ap.add_argument("--ids", default="", help="comma list: only these questions; output <variant>_pilot.jsonl")
    a = ap.parse_args()
    tag = a.variant + (f"_s{a.gen_seed}" if a.gen_seed is not None else "")
    if a.gen_seed is not None:
        GEN_KW.update(temperature=0.7, seed=a.gen_seed)
    for k, v in VARIANTS[a.variant].items():
        setattr(rag, k, v)
    rag.SYSTEM_PROMPT = rag.build_system_prompt()
    rag.HARD_STOP_S = 10 ** 9

    items = []
    if "sample" in a.set:
        for q in json.loads(QA.read_text(encoding="utf-8")):
            items.append(dict(id=q["id"], src="sample", domain=q["domain"], type=q["question_type"],
                              question=q["question"], reference=q["answer"], check=SAMPLE_CHECKS.get(q["id"])))
    if "synthetic" in a.set:
        for q in json.loads((HERE / "facts_dones.json").read_text(encoding="utf-8")):
            items.append(dict(id=q["id"], src="synthetic", domain="DONES", type=q["type"],
                              question=q["question"], reference="", check=q["answer_check"]))
    if "extended" in a.set:
        for q in json.loads((HERE / "eval_extended.json").read_text(encoding="utf-8")):
            items.append(dict(id=q["id"], src="extended", domain=q["domain"], type=q["question_type"],
                              question=q["question"], reference=q["answer"], check=None))
    if a.fast:
        items = [it for it in items if not (it["src"] == "extended" and it["domain"] != "DONES") and it["id"] not in (17, 18, 21)]
    if a.limit:
        items = items[:a.limit]
    if a.ids:
        want = {int(x) for x in a.ids.split(",")}
        items = [it for it in items if it["id"] in want]

    extra = {"provider": {"require_parameters": True}}
    if "qwen3" in a.model:
        extra["reasoning"] = {"enabled": False}
    api = Api(a.model, extra, tag)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    index = rag.build_index(str(PDFS), embed_model_path=BGE)
    if rag.MAX_CONTEXT_TOKENS == 0:
        index = None                                    # sin RAG: solo conocimiento del modelo
    install(api, tok, index)

    OUT.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for n, it in enumerate(items, 1):
        rag._state.update(t0=time.time(), answered=0)
        rag.EXPECTED_QUESTIONS, rag.TIME_BUDGET_S = 1, PER_Q_S
        t = time.time()
        for attempt in range(4):        # an API failure makes main.py fall back (e.g. no context): redo
            err0 = api.errors
            rag._state.update(t0=time.time(), answered=0, load_failed=False, ctx_log=[], notes=None, qe=None)  # fake _load leaves rag._cache
            ans = rag.answer(it["question"], str(PDFS), a.model)               # empty -> answer() would latch
            if api.errors == err0 and ans.strip():
                break
            print(f"  API error during q{it['id']}, retrying the question", flush=True)
            time.sleep(30)
        else:
            raise SystemExit(f"API keeps failing on q{it['id']}")
        ok = check(ans, it["check"]) if it["check"] else None
        rows.append(dict(it, answer=ans, auto_ok=ok, secs=round(time.time() - t, 1),
                         raw=rag._state.pop("last_raw", None), evid_ok=rag._state.pop("evid_ok", None),
                         n_kept=rag._state.pop("n_kept", None), ctx=(rag._state.pop("ctx_log", None) or [""])[-1],
                         notes=rag._state.pop("notes", None), qe=rag._state.pop("qe", None)))
        print(f"[{n}/{len(items)}] {it['id']} {it['domain']} ok={ok} {time.time() - t:.0f}s "
              f"cost=${api.stats['cost']:.3f}", flush=True)
    with (OUT / f"{tag}{'_pilot' if a.ids else ''}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    auto = [r for r in rows if r["auto_ok"] is not None]
    L = [f"# E2E {a.variant} ({a.model})\n", f"Config: {VARIANTS[a.variant]}\n",
         f"Coste: ${api.stats['cost']:.3f}, llamadas nuevas {api.stats['calls']}, en caché {api.stats['cached']}, "
         f"{(time.time() - t0) / 60:.1f} min\n",
         f"Comprobación automática: {sum(r['auto_ok'] for r in auto)}/{len(auto)} "
         f"(sintéticas {sum(r['auto_ok'] for r in auto if r['src'] == 'synthetic')}/"
         f"{sum(r['src'] == 'synthetic' for r in auto)}, ejemplo DONES "
         f"{sum(r['auto_ok'] for r in auto if r['src'] == 'sample')}/{sum(r['src'] == 'sample' for r in auto)})\n"]
    for r in rows:
        L.append(f"## {r['id']} [{r['domain']}, {r['type']}] auto_ok={r['auto_ok']}\n**Q:** {r['question']}\n")
        if r["reference"]:
            L.append(f"**Ref:** {r['reference']}\n")
        L.append(f"**A:** {r['answer']}\n")
    (OUT / f"{tag}{'_pilot' if a.ids else ''}.md").write_text("\n".join(L), encoding="utf-8")
    print(L[2], L[3])


if __name__ == "__main__":
    main()
