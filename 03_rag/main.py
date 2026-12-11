"""
RAG v2 — IEEE-CIS Technical Challenge on Domain-Specific Question Answering
with LLMs.

What changes from 02_rag (each step was measured on proxy_corpus; see
proxy_corpus/analysis/ and the paper in paper/):

  ingest    Docling (GPU when available) -> clean_markdown (IOP covers, back
            matter, repeated headers/footers, licence boilerplate removed)
            -> section-aware chunker of <=512 bge tokens with a
            "Title › Section" prefix, tables in their own chunks.
            Safety net: once Docling has used DOCLING_BUDGET_S, the remaining
            PDFs are read with PyMuPDF (same text, no section headings).
  index     bge-base-en-v1.5 embedding per chunk, plus a second "table view"
            embedding per table (caption + the sentences citing it); BM25.
  retrieve  dense + BM25, weighted RRF (k=10, BM25 weight 0.25).
  rerank    the generator itself (Olmo, already on the GPU) judges the top 50:
            P(yes) from the first-token logits of "does this passage contain
            information needed to answer the question?", fused with the
            first-stage order (RRF, LLM weight 0.5); passages with P(yes) < TAU
            are pushed behind the rest.
  domain    (submission 6) DONES question if it names IFMIF / DONES / EVEDA /
            LIPAc, or if the top-20 chunks come mostly from documents naming
            them (>= 5 mentions); 98/98 on the proxy questions. Since
            submission 8 it is decided before the search (first-stage vote),
            and DOMAIN_CFG sets the retrieval per domain: AI = query keywords
            + table views + rerank 50; DONES = submission-1 retrieval (no
            table views, rerank 30).
  context   AI questions (submission 7; submission 5 = focus for all, 65.24;
            submission 6 = focus for DONES only, 59.52): focused on the 2 documents
            with the best reranker score: their accepted chunks, each extended
            by ±1 chunk, merged into contiguous spans (one fragment per span,
            labelled with document and sections), up to 10k tokens.
            DONES questions (submission 3): the reranked fragments with their
            neighbours, up to 10k tokens. Without a rerank: the latter for all.
  generate  prompt aimed at an LLM judge (correct + complete, numbers with
            units, own knowledge allowed, false premises called out, ~250
            words), MAX_NEW_TOKENS=800, and a clock that skips the expansion /
            rerank and shortens answers if the run falls behind the 1-hour budget.
  off       measured and not adopted, kept behind USE_* switches: calculation
            step, prompt hints, evidence quotes, filtered context, title
            routing, long answers, premise check, working notes, HyDE, PyMuPDF only,
            query keywords (submission 4: 57.62, -2 DONES vs submission 3).

Needs local copies of Docling's layout model and of bge-base-en-v1.5 next to
this file (see build.sh): the evaluation environment has no internet access.

Local-testing hooks (environment variables, all optional, unset at eval):
  RAG_MD_CACHE   directory with <pdf stem>.md already produced by Docling;
                 used instead of running Docling for those files.
  RAG_EMB_CACHE  directory where chunk embeddings are cached by content hash.
"""

import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
DOCLING_MODELS = HERE / "docling_models"
EMBED_MODEL_PATH = str(HERE / "embed_model")          # BAAI/bge-base-en-v1.5
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CHUNK_MAX_TOKENS = 512            # bge tokens, prefix included
# Switches for the changes of submission 2 (58.57 vs 63.81 of submission 1: about -2 DONES and
# +1 AI questions). They went in together, so they are tested again one by one.
USE_CALC = False                  # program-of-thought calculation step
USE_PROMPT_HINTS = False          # flattened tables / IFMIF vs DONES values / calculation hints
USE_TABLE_VIEWS = True            # second embedding per table: caption + citing sentences (submission 3)
MAX_CONTEXT_TOKENS = 10_000       # generator tokens (16k in submission 2)
MAX_NEW_TOKENS = 800
USE_EVIDENCE = False              # ASKED / EVIDENCE / ANSWER in one generation, only ANSWER returned
EVIDENCE_MAX_NEW_TOKENS = 300     # extra tokens for the ASKED + EVIDENCE parts
USE_FILTERED_CONTEXT = False      # context = reranker-accepted chunks (p >= tau) + neighbours, not 10k
USE_TITLE_ROUTING = False         # H1: question names a paper (title / "Name:" prefix) -> its chunks first
ROUTE_TOP = 20                    # chunks of the routed paper(s) put at the head of the first stage
USE_LONG_ANSWERS = False          # H2: no ~250-word limit, complete answers like the references
USE_REVERSED_CONTEXT = False      # best fragments last (next to the question), question also before
USE_PREMISE_CHECK = False         # check every key term of the question against the fragments
USE_NOTES = False                 # 2 calls: working notes (premise / conflicting values / key point), then the answer
NOTES_MAX_NEW_TOKENS = 200        # ~10 s at ~20 tok/s; skipped when the clock is short
# Query expansion (submission 4): the generator lists search keywords, used as one more BM25 list in
# the first-stage fusion. Proxy (16_query_expand.py, final 10k context after the rerank): the key fact
# reaches the context in 94/98 questions instead of 90/98, none lost. HyDE (a hypothetical answer
# passage, dense only) gave no more on top of the keywords there, and invents DONES numbers: off.
USE_QE_KEYWORDS = False           # submission 4 (57.62): off again
USE_DOC_FOCUS = True              # E9: context = contiguous spans from the FOCUS_DOCS best documents (by rerank P(yes))
FOCUS_DOCS = 2                    # near-duplicate versions (FEC paper vs. NF paper) count as one
FOCUS_WINDOW = 1                  # each accepted chunk extended by ±FOCUS_WINDOW chunks of the same document
USE_CONFLICT_RULE = False         # E11: fragments disagree on a value -> pick ONE (matching facility/stage, best-ranked, newest)
USE_DOMAIN_ROUTE = True           # submissions 6-7: focus context only for the questions of FOCUS_DOMAIN
FOCUS_DOMAIN = "AI"               # submission 6 = "DONES" (59.52); decoding 3/5/6: focus = +4 AI, -1 DONES -> "AI"
# Submission 8: one experiment per domain (the platform is deterministic, so the score splits exactly).
# The domain is decided before the search (name in the question, else first-stage vote).
# Submission 8 (66.67): AI keywords +1, DONES with the submission-1 retrieval -1 -> DONES back to submission 3/7.
# Submission 9 (AI): after the usual focus context (10k), the rest of the focus papers in PDF order up to
# focus_fill tokens (leader: 77 in 771 s; hypothesis = much more of the named paper).
DOMAIN_CFG = {
    # Submission 9 (55.24): -31 in 3a+7d -> AI -8 / DONES -1 or AI -1 / DONES -4; both changes dropped.
    # Submission 10: DONES = submission 7 (unchanged); AI = submission 8 (focus + keywords) with the
    # submission-1 retrieval (no table views, rerank 30): with build_context that pair was +3 AI.
    "AI":    dict(keywords=True,  rerank_top=30, views=False),
    "DONES": dict(keywords=False, rerank_top=50, views=True),    # retrieval = submissions 3/7
}
DOMAIN_VOTE_TOP = 20              # question domain = P(yes)-weighted vote of the domains of the top chunks
DONES_NAMES = re.compile(r"\b(ifmif|dones|eveda|lipac)\b", re.I)
DONES_NAME_MIN = 5                # document domain: >= this many mentions -> DONES (36/36 on the proxy corpus,
                                  # AI papers 0; physics-keyword density failed on control-system and AI "fusion" papers)
USE_QE_HYDE = False
QE_KW_WEIGHT = 0.25
QE_HYDE_WEIGHT = 0.5
QE_KW_MAX_NEW_TOKENS = 100        # ~30-60 tokens in practice, ~2-3 s
QE_HYDE_MAX_NEW_TOKENS = 220
CALC_MAX_NEW_TOKENS = 400         # the Python program of the calculation step
CALC_TIMEOUT_S = 10

FUSION_K, BM25_WEIGHT = 10, 0.25   # re-tuned with PDF titles (manifest titles leaked query words)
RERANK_TOP = 50                   # candidates judged by the LLM (30 left table facts at ranks 31-40 out)
RERANK_WEIGHT = 0.5               # LLM order vs. first-stage order in the fusion
RERANK_TAU = 0.5                  # P(yes) below this -> pushed behind the rest
RERANK_MIN_KEEP = 5
RERANK_DOC_TOKENS = 600
RERANK_BATCH = 6
NEIGHBOURS_OF_TOP = 3

# Time budget for the whole run. The platform's 1-hour limit counts from when
# the code starts (model loading included) and a run that exceeds it fails
# with no score, so the clock starts at import and the margins are generous.
TIME_BUDGET_S = 54 * 60           # target end of the last answer
HARD_STOP_S = 57 * 60             # past this, answer "" instantly rather than fail the run
DOCLING_BUDGET_S = 22 * 60
USE_DOCLING = True                # False: every PDF via PyMuPDF (no layout model, ~instant)
EXPECTED_QUESTIONS = 50

def build_system_prompt():
    return (
    "You are a domain expert in artificial-intelligence research and in the IFMIF-DONES "
    "fusion neutron source (including its predecessor IFMIF/EVEDA). You are given fragments "
    "retrieved by a search engine from a corpus of scientific documents; some of them may be "
    "irrelevant, so use only those that actually address the question.\n"
    "Answer guidelines:\n"
    "- Give a correct and complete answer: state the key facts, names, mechanisms and, "
    "whenever they exist, the exact numbers with their units.\n"
    "- Start with the direct answer, then add the supporting details or reasoning that the "
    "question asks for (causes, steps, comparisons, implications).\n"
    "- If the fragments do not contain the answer, answer from your own expert knowledge.\n"
    "- If the question rests on a false or inaccurate premise, say so explicitly and give "
    "the correct information.\n"
    + ((
        "- Tables in the fragments are flattened into one line: the column headers first, then "
        "each row as its label, its unit and one value per column. Read the right row and column.\n"
        "- Copy numbers exactly as written, with their units. When documents or design stages "
        "(IFMIF, IFMIF/EVEDA, IFMIF-DONES) give different values, give the one asked for and "
        "also mention the other one, saying where each comes from.\n"
        "- When a calculation is needed, give the formula, the input values with units and the "
        "result (also in SI units when they differ). Standard physical data that the fragments "
        "lack (densities, half-lives, constants) may come from your own knowledge.\n"
    ) if USE_PROMPT_HINTS else "")
    + ((
        "- Before accepting the question's premise, check that each of its key terms (the facility "
        "or design stage: IFMIF, IFMIF/EVEDA or IFMIF-DONES; the component or system; the operating "
        "mode, e.g. on-line vs off-line; the material; the named method or model) appears with that "
        "meaning in the fragments. If one does not match (e.g. the question asks about an on-line "
        "device but only an off-line one exists, or a value is for a different facility), say that "
        "the premise is inaccurate and give the correct information.\n"
    ) if USE_PREMISE_CHECK else "")
    + ((
        "- Fragments may come from different documents or design versions and give different "
        "values for the same quantity (e.g. an older design with other numbers). Then give the value "
        "from the fragment that refers exactly to the facility, design stage and component asked "
        "about; if several do, prefer the most relevant fragment (Fragment 1 is the most relevant) "
        "and the most recent design. Give that single value as the answer; do not average, mix or "
        "recompute values from different sources.\n"
    ) if USE_CONFLICT_RULE else "")
    + ("- Be complete: cover every part of the question with all the relevant details, no "
       "preamble, and do not mention the fragments, the context or the search engine."
       if USE_LONG_ANSWERS else
       "- Be concise: at most about 250 words, no preamble, and do not mention the fragments, "
       "the context or the search engine.")
    )


SYSTEM_PROMPT = build_system_prompt()

# Submission 9 (DONES): short system prompt. Instructions never helped on the platform (E1, E6, E11,
# submission 2); this drops "complete ... mechanisms, implications" (invites padding) and "answer from
# your own knowledge" (invites invented facility numbers), keeping general knowledge for basic physics.
SIMPLE_SYSTEM_PROMPT = (
    "You are an expert on the IFMIF-DONES fusion neutron source and its predecessors (IFMIF, "
    "IFMIF/EVEDA). Answer the question using the fragments retrieved from the document corpus; "
    "some of them may be irrelevant. Start with the direct answer, giving numbers exactly as written "
    "with their units, then explain briefly. You may use general scientific knowledge, but do not "
    "invent facility-specific values. If the question's premise is wrong, say so. At most about "
    "250 words, no preamble, and do not mention the fragments."
)
SYSTEM_PROMPTS = {"simple": SIMPLE_SYSTEM_PROMPT}


def _system():
    """System prompt of the current question (per-domain, see DOMAIN_CFG)."""
    return _state.get("system") or SYSTEM_PROMPT

EVIDENCE_PROMPT = (
    "\n\nWork in three labelled parts, in this order:\n"
    "ASKED: one line saying exactly what is asked (the quantity or fact, and which machine, "
    "design stage or paper it refers to: IFMIF, IFMIF/EVEDA, IFMIF-DONES, or another system), and "
    "whether the premise of the question is true according to the fragments (if not, why).\n"
    "EVIDENCE: up to 3 short verbatim quotes from the fragments that contain the answer, each as "
    "[Fragment n] \"quote\" (for a flattened table row, quote the row label, its unit and the right "
    "value). Check that each quote is about the thing asked and not about a different machine, "
    "design stage or component. If no fragment contains the answer, write NONE.\n"
    "ANSWER: the final answer, following the answer guidelines and based on the EVIDENCE quotes. "
    "Only the ANSWER part is shown to the reader."
)
_ANSWER_MARK = re.compile(r"(?:^|\n)[ \t]*[#*_ ]*ANSWER[*_ ]*:[*_ ]*", re.I)


def split_evidence(text):
    """Returns (ANSWER part, True), or (whole text, False) if the marker is missing."""
    m = list(_ANSWER_MARK.finditer(text))
    out = text[m[-1].end():].strip() if m else ""
    return (out, True) if out else (text.strip(), False)


CALC_PROMPT = (
    "\n\nBefore answering: does this question need a numerical calculation (a formula, a unit "
    "conversion, a ratio, a product, rounding...) rather than just copying a number? If not, "
    "reply exactly NONE. If it does, reply with only a short self-contained Python 3 program "
    "in a ```python block, using only the math module: define every input value as a "
    "variable with a comment giving its unit and source (a fragment, or standard physical "
    "data), compute the result and print it rounded to 4 significant figures with its units (and in "
    "SI units if different)."
)
NOTES_PROMPT = (
    "\n\nDo not answer yet. Write short working notes (at most about 120 words) in exactly this "
    "format and nothing else:\n"
    "PREMISE: does every key term of the question (the component, its mode such as on-line/off-line, "
    "the machine or stage IFMIF / IFMIF/EVEDA / IFMIF-DONES, counts, the paper or method named) match "
    "what the fragments say? Write OK, or what is wrong and what the fragments say instead. Only call "
    "the premise wrong when the fragments contradict it (they say something different about the same "
    "thing, e.g. off-line instead of on-line, one accelerator instead of two); a term that the "
    "fragments simply do not mention is not a wrong premise.\n"
    "VALUES: if the fragments give different values for what is asked, list each with its "
    "[Fragment n] and the machine, design stage or year it refers to, and say which one applies to "
    "the question; otherwise write none.\n"
    "KEY: in one line, the main method, mechanism or reason the question asks for, named as in the "
    "fragments (e.g. the code or model used, the stated cause)."
)
NOTES_FEEDBACK = (
    "\n\nWorking notes prepared from the fragments (not shown to the reader; follow them):\n{notes}\n\n"
    "Now answer, following the answer guidelines. If the PREMISE note says the premise is wrong, "
    "say so first and give what the fragments actually say. Use the value the VALUES note says "
    "applies, and make the KEY point explicit.\nQuestion: {question}"
)
CALC_FEEDBACK = (
    "\n\nA Python program was run for this question; use its result if its inputs are right, "
    "and correct it otherwise:\n```python\n{code}\n```\nOutput:\n{out}"
)

RERANK_PROMPT = (
    "You are judging retrieval results for a question-answering system.\n\n"
    "Question: {q}\n\nPassage (from: {src}):\n{doc}\n\n"
    "Does this passage contain information needed to answer the question? "
    "Answer only \"yes\" or \"no\"."
)

_cache = {}
_state = {"t0": time.time(), "answered": 0}


def _log(msg):
    t = time.time() - _state["t0"] if _state["t0"] else 0.0
    print(f"[rag {t:7.1f}s] {msg}", flush=True)


# ════════════════════════════ text extraction ════════════════════════════

def _docling_converter():
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(
        artifacts_path=str(DOCLING_MODELS),
        do_ocr=False,              # born-digital corpus
        do_table_structure=False,  # avoids needing cv2/libGL, not in the image
        document_timeout=180,      # one pathological PDF can't eat the budget
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.AUTO),
    )
    if torch.cuda.is_available():
        opts.layout_batch_size = 32
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _pymupdf_text(pdf_path):
    """Fallback extraction: text blocks as paragraphs (no headings)."""
    import fitz
    paras = []
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            for b in page.get_text("blocks"):
                if b[6] == 0:
                    t = re.sub(r"-\n(?=[a-z])", "", b[4])
                    t = re.sub(r"\s*\n\s*", " ", t).strip()
                    if t:
                        paras.append(t)
    return "\n\n".join(paras)


def _pdf_meta_title(pdf_path):
    try:
        import fitz
        with fitz.open(str(pdf_path)) as doc:
            return (doc.metadata or {}).get("title") or ""
    except Exception:
        return ""


def _extract_all(pdfs):
    """{stem: (markdown_or_text, method)} for every PDF, within DOCLING_BUDGET_S."""
    texts = {}
    md_cache = os.environ.get("RAG_MD_CACHE")
    todo = []
    for p in pdfs if USE_DOCLING else []:
        f = Path(md_cache) / f"{p.stem}.md" if md_cache else None
        if f is not None and f.exists():
            texts[p.stem] = (f.read_text(encoding="utf-8"), "cache")
        else:
            todo.append(p)
    if todo:
        t_start = time.time()
        try:
            converter = _docling_converter()
            results = converter.convert_all([str(p) for p in todo], raises_on_error=False)
            for res in results:
                stem = Path(str(res.input.file)).stem
                try:
                    md = res.document.export_to_markdown() if res.document is not None else ""
                except Exception:
                    md = ""
                if len(md.strip()) > 200:
                    texts[stem] = (md, "docling")
                if time.time() - t_start > DOCLING_BUDGET_S:
                    _log(f"Docling budget reached after {len(texts)} PDFs; falling back to PyMuPDF")
                    break
            del converter
        except Exception as e:                       # Docling unusable -> everything via PyMuPDF
            _log(f"Docling failed ({e!r}); using PyMuPDF")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    for p in pdfs:
        if p.stem not in texts:
            try:
                texts[p.stem] = (_pymupdf_text(p), "pymupdf")
            except Exception as e:
                _log(f"skipping {p.name}: {e!r}")
    n = Counter(m for _, m in texts.values())
    _log(f"extracted {len(texts)}/{len(pdfs)} PDFs: {dict(n)}")
    return texts


# ════════════════════════════ cleaning ════════════════════════════
# (ported from proxy_corpus/analysis/03_clean_eval.py)

REF_LINE = re.compile(r"(\[\d+\]|^\s*\d+\.\s+[A-Z]|et al\.|doi|arxiv|proceedings|vol\.|pp\.|\(\d{4}\))", re.I | re.M)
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
MD_LINK = re.compile(r"\[([^\]]*)\]\((?:https?|mailto):[^)]*\)")


def _strip_iop_cover(lines):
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


def _is_ref_like(text):
    n = max(1, len(text))
    return len(REF_LINE.findall(text)) / max(1, n / 200) > 1.2 and len(re.findall(r"\b(19|20)\d{2}\b", text)) >= 2


def _split_sections(lines):
    secs, cur_h, cur = [], "", []
    for l in lines:
        if re.match(r"^#{1,6}\s", l):
            secs.append((cur_h, cur))
            cur_h, cur = l.lstrip("#").strip(), []
        else:
            cur.append(l)
    secs.append((cur_h, cur))
    return secs


def clean_markdown(md):
    lines = [l for l in md.splitlines() if l.strip() != "<!-- image -->"]
    lines = _strip_iop_cover(lines)
    lines = [MD_LINK.sub(r"\1", l) for l in lines]
    lines = [l for l in lines if not re.fullmatch(r"\s*(.*\(\d+pp\)|https?://doi\.org/\S+|doi:\s*\S+)\s*", l, re.I)]
    cnt = Counter(l.strip() for l in lines if l.strip() and not l.lstrip().startswith(("|", "#")) and len(l.strip()) < 120)
    rep = {l for l, n in cnt.items() if n >= 3 and not re.fullmatch(r"[-*•]?\s*", l)}
    lines = [l for l in lines if l.strip() not in rep and not BOILER.match(l.strip().lstrip("-[ "))]
    out, in_refs = [], False
    for h, body in _split_sections(lines):
        hn = re.sub(r"^[0-9IVXA-Z]{0,4}[.)]?\s*", "", h).strip() if h else ""
        text = "\n".join(body)
        if h and (BACK_MATTER.match(hn) or BACK_MATTER.match(h)):
            in_refs = in_refs or bool(re.match(r"^(references?|bibliography|literature)", hn, re.I))
            continue
        if in_refs:
            if _is_ref_like(text) or not text.strip():
                continue
            in_refs = False
        if h:
            out.append(f"## {h}")
        out.extend(body)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _strip_plain_references(text):
    """PyMuPDF fallback has no headings: cut at the last 'References' paragraph
    if it sits in the second half of the document."""
    m = None
    for m in re.finditer(r"(?:^|\n\n)(references|bibliography)\s*(?=\n\n)", text, re.I):
        pass
    return text[:m.start()] if m and m.start() > 0.5 * len(text) else text


def _plausible_title(t):
    t = (t or "").strip()
    return (15 <= len(t) <= 250 and not re.match(r"(microsoft word|untitled|arxiv|iaea\b)", t, re.I)
            and not re.search(r"\.(pdf|docx?|tex|dvi)$", t, re.I)
            and sum(c.isalpha() for c in t) / len(t) > 0.6)


def _guess_title(clean_md, meta_title):
    if _plausible_title(meta_title):
        return re.sub(r"\s+", " ", meta_title).strip()
    for line in clean_md.splitlines()[:40]:
        s = line.strip("# ").strip()
        if line.startswith("#") and 15 < len(s) < 200 and not re.match(
                r"(abstract|introduction|contents|paper|editorial|special topic|you may also like|article|"
                r"conference pre-?print|pre-?print|accepted manuscript|author'?s? (accepted )?manuscript)|.*open access",
                s, re.I):
            return s
    return ""


# ════════════════════════════ chunking ════════════════════════════

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


class Chunker:
    """Section-aware packer: paragraphs up to max_tokens (prefix included),
    long paragraphs split by sentence then by tokens, ~15 % sentence overlap,
    tables in their own chunks with their caption, tiny sections merged into
    the next one."""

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
        out = []
        for s in SENT_SPLIT.split(para):
            out.extend([s] if self.n(s) <= budget else self.hard_split(s, budget))
        return [(u, k == 0) for k, u in enumerate(out)]

    @staticmethod
    def join(units):
        return "".join(("\n" if new and i else (" " if i else "")) + u for i, (u, new) in enumerate(units))

    def pack(self, prefix, paras):
        budget = self.max - 8 - self.n(prefix + "\n")
        units = [u for p in paras for u in self.units(p, budget)]
        chunks, cur, cur_n = [], [], 0
        for u in units:
            un = self.n(u[0])
            if cur and cur_n + un + 1 > budget:
                chunks.append(cur)
                tail, tn = [], 0
                for s in reversed(cur):
                    sn = self.n(s[0])
                    if tn + sn > self.overlap:
                        break
                    tail.insert(0, s)
                    tn += sn + 1
                cur, cur_n = (tail, tn) if tn + un + 1 <= budget else ([], 0)
            cur.append(u)
            cur_n += un + 1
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
        rows, pending, sec = [], [], "Front matter"
        for h, body in _split_sections(md.splitlines()):
            paras = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
            if not paras and not h:
                continue
            prose, tables = [], []
            for p in paras:
                if any(l.lstrip().startswith("|") for l in p.splitlines()):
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


# ════════════════════════════ index ════════════════════════════

STOP = set("""a an the of and or in on to for with by from as at is are was were be been this that these those
it its we our their they not no can may also which such than then there here into over under between
using use used based both each other more most all any one two three al et fig figure table eq""".split())


def bm25_tok(s):
    return [t for t in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", s.lower()) if t not in STOP]


_CAP_NUM = re.compile(r"^(?:table|tab\.)\s*([\dIVX]+)", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def table_views(chunks, max_cites=3):
    """{chunk id: text} for table chunks: prefix + caption + the document's sentences that
    cite the table ("... detailed in table 2"). A flattened table embeds poorly; its caption
    and the prose about it say what it contains."""
    by_doc = {}
    for c in chunks:
        if c["kind"] == "prose":
            by_doc.setdefault(c["doc"], []).extend(_SENT.split(c["text"]))
    views = {}
    for i, c in enumerate(chunks):
        if c["kind"] != "table":
            continue
        m = _CAP_NUM.match(c["text"])
        cap = c["text"].split("\n", 1)[0] if m else ""
        cites = []
        if m:
            pat = re.compile(rf"\b(?:table|tab\.)\s*{re.escape(m.group(1))}\b", re.I)
            for s in by_doc.get(c["doc"], []):
                s = s.strip()
                if pat.search(s) and s not in cites:
                    cites.append(s)
                    if len(cites) == max_cites:
                        break
        if cap or cites:
            views[i] = c["prefix"] + "\n" + " ".join([cap] + cites)
    return views


class Index:
    def __init__(self, chunks, embeddings, embedder, bm25, view_ids=(), view_E=None):
        self.chunks, self.E, self.embedder, self.bm25 = chunks, embeddings, embedder, bm25
        self.view_ids = np.asarray(view_ids, dtype=int)
        self.view_E = view_E
        self.doc_of = np.asarray([c["doc"] for c in chunks])
        try:
            self.title_keys = _title_keys({c["doc"]: c.get("title") or "" for c in chunks})
        except Exception as e:
            _log(f"title keys failed ({e!r})")
            self.title_keys = {}

    def route_docs(self, question):
        """Documents whose title (or the 'Name:' before the colon) the question names; [] if
        none or ambiguous (> 3)."""
        try:
            from rapidfuzz import fuzz
        except Exception:
            return []
        qn = re.sub(r"\s+", " ", question)
        ql = qn.lower()
        hits = []
        for d, (t, names) in self.title_keys.items():
            ok = any(re.search(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", ql if ci else qn)
                     for n, ci in names)
            if not ok and 25 <= len(t) <= len(ql):
                ok = fuzz.partial_ratio(t, ql) >= 90
            if ok:
                hits.append(d)
        return hits if len(hits) <= 3 else []

    def _dense_scores(self, text, prefix, views=True):
        q = self.embedder.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False)[0]
        s = self.E @ q
        if views and self.view_E is not None and len(self.view_ids):
            s[self.view_ids] = np.maximum(s[self.view_ids], self.view_E @ q)
        return s

    def first_stage(self, question, depth=400, keywords=None, hyde=None, views=True):
        """Weighted RRF of dense(question) + BM25(question), plus (query expansion, when given)
        BM25 over generated keywords and dense over a hypothetical answer passage."""
        s = self._dense_scores(question, QUERY_PREFIX, views)
        bm25 = self.bm25 if views else getattr(self, "bm25_plain", self.bm25)
        dense = np.argsort(-s)[:depth].tolist()
        bm = np.argsort(-bm25.get_scores(bm25_tok(question)))[:depth].tolist()
        lists, weights = [dense, bm], [1.0, BM25_WEIGHT]
        if hyde:
            lists.append(np.argsort(-self._dense_scores(hyde, "", views))[:depth].tolist())
            weights.append(QE_HYDE_WEIGHT)
        if keywords:
            lists.append(np.argsort(-bm25.get_scores(bm25_tok(keywords)))[:depth].tolist())
            weights.append(QE_KW_WEIGHT)
        fused = wrrf(lists, weights, FUSION_K)
        if USE_TITLE_ROUTING:
            docs = self.route_docs(question)
            if docs:
                ids = np.where(np.isin(self.doc_of, docs))[0]
                head = ids[np.argsort(-s[ids])][:ROUTE_TOP].tolist()
                hs = set(head)
                fused = head + [c for c in fused if c not in hs]
        return fused


GENERIC_NAMES = {"editorial", "review", "letter", "preface", "erratum", "corrigendum", "introduction"}


def _title_keys(titles):
    """{doc: (lower title, [(name, case_insensitive)])} where name is the distinctive 'Name'
    before ':' / ' - ' of the title (e.g. 'WinStat', 'Mamba', 'BRIDGE'). A name shared by > 2
    titles (e.g. 'IFMIF-DONES') is not distinctive. CamelCase or digit names match in any case;
    the rest (all-caps, plain words) only with the title's own casing ('BRIDGE' != 'bridge')."""
    norm = {d: re.sub(r"\s+", " ", t).strip() for d, t in titles.items()}
    low = [t.lower() for t in norm.values()]
    out = {}
    for d, t in norm.items():
        names = []
        m = re.match(r"\s*([^:]{3,40}?)\s*(?::| - | – | — )", t)
        if m:
            n = m.group(1).strip(" .\"'")
            nl = n.lower()
            if (len(n) >= 4 and len(n.split()) <= 3 and nl not in GENERIC_NAMES
                    and not nl.startswith("the ") and sum(nl in x for x in low) <= 2):
                mixed = bool(re.search(r"\d", n) or re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", n))
                names.append((nl if mixed else n, mixed))
        out[d] = (t.lower(), names)
    return out


def wrrf(lists, weights, k):
    sc = {}
    for rl, w in zip(lists, weights):
        for r, i in enumerate(rl):
            sc[i] = sc.get(i, 0.0) + w / (k + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]


def _load_embedder(path, device):
    try:
        return SentenceTransformer(path, device=device)
    except Exception as e:
        # bge = BERT + CLS pooling + L2 norm; rebuild it from the raw HF files
        _log(f"SentenceTransformer({path}) failed ({e!r}); building it by hand")
        from sentence_transformers import models
        word = models.Transformer(path, max_seq_length=CHUNK_MAX_TOKENS)
        pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="cls")
        return SentenceTransformer(modules=[word, pool, models.Normalize()], device=device)


def build_index(corpus_dir, embed_model_path=EMBED_MODEL_PATH):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pdfs = sorted(Path(corpus_dir).glob("*.pdf"))
    texts = _extract_all(pdfs)

    embedder = _load_embedder(embed_model_path, device)
    embedder.max_seq_length = CHUNK_MAX_TOKENS
    chunker = Chunker(CHUNK_MAX_TOKENS, embedder.tokenizer)

    chunks = []
    for p in pdfs:
        if p.stem not in texts:
            continue
        raw, method = texts[p.stem]
        try:
            if method == "pymupdf":
                clean = _strip_plain_references(raw)
            else:
                clean = clean_markdown(raw)
            title = _guess_title(clean, _pdf_meta_title(p))
            rows = chunker.chunk_doc(title, clean)
        except Exception as e:
            _log(f"chunking failed for {p.name}: {e!r}")
            continue
        for k, r in enumerate(rows):
            r.update(doc=p.stem, title=title, idx=k, emb_text=r["prefix"] + "\n" + r["text"])
            chunks.append(r)
    _log(f"{len(chunks)} chunks from {len(texts)} documents")

    def embed(texts):
        cache_dir = os.environ.get("RAG_EMB_CACHE")
        if cache_dir:
            h = hashlib.md5(("\x00".join(texts) + embed_model_path).encode()).hexdigest()[:12]
            cache_f = Path(cache_dir) / f"rag_emb_{h}.npy"
            if cache_f.exists():
                return np.load(cache_f)
        out = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                              batch_size=64 if device == "cuda" else 16).astype(np.float32)
        if cache_dir:
            np.save(cache_f, out)
        return out

    emb_texts = [c["emb_text"] for c in chunks]
    E = embed(emb_texts)
    try:
        views = table_views(chunks) if USE_TABLE_VIEWS else {}
    except Exception as e:
        _log(f"table views failed ({e!r})")
        views = {}
    view_ids = sorted(views)
    view_E = embed([views[i] for i in view_ids]) if view_ids else None
    bm25 = BM25Okapi([bm25_tok(t + ("\n" + views[i] if i in views else "")) for i, t in enumerate(emb_texts)])
    bm25_plain = BM25Okapi([bm25_tok(t) for t in emb_texts]) if views else bm25
    _log(f"index ready ({len(view_ids)} table views)")
    index = Index(chunks, E, embedder, bm25, view_ids, view_E)
    index.bm25_plain = bm25_plain
    return index


# ════════════════════════════ generator + LLM rerank ════════════════════════════

def _load(model_id, corpus_dir):
    if model_id not in _cache:
        try:
            index = build_index(corpus_dir)
        except Exception as e:                       # no retrieval rather than no run
            _log(f"index build failed ({e!r}); answering without context")
            index = None
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        cuda = torch.cuda.is_available()
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16 if cuda else torch.float32, device_map="cuda" if cuda else "cpu",
        )
        model.eval()

        def first_ids(words):
            out = set()
            for w in words:
                t = tokenizer.encode(w, add_special_tokens=False)
                if t:
                    out.add(t[0])
            return sorted(out)

        yes_no = (first_ids(["yes", "Yes", " yes", " Yes"]), first_ids(["no", "No", " no", " No"]))
        _cache[model_id] = (tokenizer, model, index, yes_no)
        _log(f"generator loaded ({model_id})")
    return _cache[model_id]


def _truncate(tokenizer, s, n):
    ids = tokenizer.encode(s, add_special_tokens=False)
    return s if len(ids) <= n else tokenizer.decode(ids[:n])


@torch.no_grad()
def llm_scores(tokenizer, model, yes_no, question, chunks):
    """P(yes) for each chunk, from the first generated token's logits."""
    yes, no = yes_no
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": RERANK_PROMPT.format(
            q=question, src=c["prefix"], doc=_truncate(tokenizer, c["text"], RERANK_DOC_TOKENS))}],
        tokenize=False, add_generation_prompt=True) for c in chunks]
    out = []
    for s in range(0, len(prompts), RERANK_BATCH):
        enc = tokenizer(prompts[s:s + RERANK_BATCH], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        y = torch.logsumexp(logits[:, yes], dim=1)
        n = torch.logsumexp(logits[:, no], dim=1)
        out.extend(torch.sigmoid(y - n).tolist())
    return out


QE_KW_PROMPT = (
    "List 5 to 10 search keywords or short phrases (technical terms, names, acronyms, words that "
    "a passage answering this question would contain, including synonyms of the question's words). "
    "One per line, no numbering, no explanations.\n\nQuestion: {q}"
)
QE_HYDE_PROMPT = (
    "Write a short passage (about 100 words) that could appear in the scientific paper that answers "
    "the question below. Use the technical terms, names, acronyms and kind of numbers such a paper "
    "would use. Write only the passage.\n\nQuestion: {q}"
)


def _generate_plain(tokenizer, model, prompt, max_new):
    """One user turn, no system prompt (the query-expansion prompts are self-contained)."""
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def query_expansion(question, tokenizer, model, use_kw=None):
    """(keywords, hyde) texts for first_stage; None for what is off or fails."""
    kw = hyde = None
    use_kw = USE_QE_KEYWORDS if use_kw is None else use_kw
    if use_kw:
        try:
            kw = _generate_plain(tokenizer, model, QE_KW_PROMPT.format(q=question), QE_KW_MAX_NEW_TOKENS)
            kw = re.sub(r"\s+", " ", kw).strip() or None
        except Exception as e:
            _log(f"keyword expansion failed ({e!r})")
    if USE_QE_HYDE:
        try:
            hyde = _generate_plain(tokenizer, model, QE_HYDE_PROMPT.format(q=question), QE_HYDE_MAX_NEW_TOKENS) or None
        except Exception as e:
            _log(f"HyDE expansion failed ({e!r})")
    if torch.cuda.is_available() and (kw is None and use_kw or hyde is None and USE_QE_HYDE):
        torch.cuda.empty_cache()
    return kw, hyde


def rank(question, index, tokenizer=None, model=None, yes_no=None, rerank=True, keywords=None, hyde=None,
         views=True, rerank_top=None):
    """Chunk ids in context order. Without a model (or rerank=False), the
    first-stage weighted fusion order."""
    base = index.first_stage(question, keywords=keywords, hyde=hyde, views=views)
    rerank_top = RERANK_TOP if rerank_top is None else rerank_top
    if not rerank or model is None or not base:
        return base, None
    cand = base[:rerank_top]
    p = dict(zip(cand, llm_scores(tokenizer, model, yes_no, question, [index.chunks[c] for c in cand])))
    llm_order = sorted(cand, key=lambda c: -p[c])
    fused = wrrf([llm_order, cand], [RERANK_WEIGHT, 1.0], FUSION_K)
    kept = [c for c in fused if p[c] >= RERANK_TAU]
    if len(kept) < RERANK_MIN_KEEP:
        kept = fused[:RERANK_MIN_KEEP]
    dropped = [c for c in fused if c not in set(kept)]
    return kept + base[rerank_top:] + dropped, p


def build_context(order, index, tokenizer, max_tokens=None, neighbours=NEIGHBOURS_OF_TOP):
    max_tokens = MAX_CONTEXT_TOKENS if max_tokens is None else max_tokens
    chunks = index.chunks
    # continuation chunk (same document and section) right after each of the best ones
    seq, seen = [], set()
    for r, c in enumerate(order):
        if c in seen:
            continue
        seq.append(c); seen.add(c)
        if r < neighbours and c + 1 < len(chunks) and c + 1 not in seen:
            nxt = chunks[c + 1]
            if nxt["doc"] == chunks[c]["doc"] and nxt["section"] == chunks[c]["section"]:
                seq.append(c + 1); seen.add(c + 1)
    parts, used = [], 0
    for c in seq:
        ch = chunks[c]
        block = f"[Fragment {len(parts) + 1}] Source: {ch['prefix']}\n{ch['text']}"
        n = len(tokenizer.encode(block, add_special_tokens=False)) + 2
        if used + n > max_tokens:
            if not parts:
                parts.append(_truncate(tokenizer, block, max_tokens))
            break
        parts.append(block)
        used += n
    if not parts:
        return ""
    return ("Fragments retrieved from the document corpus (most relevant first):\n\n"
            + "\n\n".join(parts) + "\n\n---\n\nQuestion: ")


def _doc_key(title):
    """Normalised title, to merge near-duplicate versions of one paper (conference vs. journal)."""
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()[:60]


def doc_domains(index):
    """Domain of every document (True = DONES): it names IFMIF / DONES / EVEDA / LIPAc often enough."""
    if getattr(index, "doc_dones", None) is None:
        n = {}
        for c in index.chunks:
            n[c["doc"]] = n.get(c["doc"], 0) + len(DONES_NAMES.findall(c["text"]))
        index.doc_dones = {d: k >= DONES_NAME_MIN for d, k in n.items()}
    return index.doc_dones


def question_is_dones(question, order, p, index):
    """The question names the facility, or the P(yes)-weighted vote of the document domains of the top
    DOMAIN_VOTE_TOP chunks says DONES (ties -> DONES)."""
    if DONES_NAMES.search(question):
        _state["dones_vote"] = "name"
        return True
    dd = doc_domains(index)
    top = [c for c in order[:DOMAIN_VOTE_TOP] if c < len(index.chunks)]
    w = [max(p.get(c, 0.0), 0.01) if p else 1.0 for c in top]
    if not top:
        return True
    v = sum(wi for c, wi in zip(top, w) if dd.get(index.chunks[c]["doc"], False)) / sum(w)
    _state["dones_vote"] = round(v, 2)
    return v >= 0.5


def build_focus_context(order, p, index, tokenizer, max_tokens=None, fill_tokens=0):
    """E9: pick the FOCUS_DOCS documents with the best reranker score (max P(yes), ties by number of
    candidates), take their candidates with p >= tau (at least 2 per document) as seeds, extend each
    by ±FOCUS_WINDOW chunks, merge into contiguous spans and write one fragment per span.
    fill_tokens > max_tokens (submission 9): after those fragments (unchanged), the chunks of the same
    documents not yet in the context, document by document in PDF order, up to fill_tokens in total."""
    max_tokens = MAX_CONTEXT_TOKENS if max_tokens is None else max_tokens
    chunks = index.chunks
    if getattr(index, "doc_range", None) is None:
        rng = {}
        for i, c in enumerate(chunks):
            rng[c["doc"]] = (rng.get(c["doc"], (i, i))[0], i)
        index.doc_range = rng
    cand = [c for c in order if c in p]
    best, count = {}, {}
    for c in cand:
        d = chunks[c]["doc"]
        best[d] = max(best.get(d, 0.0), p[c]); count[d] = count.get(d, 0) + 1
    docs, keys = [], set()
    for d in sorted(best, key=lambda d: -(best[d] + 0.01 * count[d])):
        k = _doc_key(chunks[index.doc_range[d][0]]["title"])
        if k and k in keys:
            continue
        docs.append(d); keys.add(k)
        if len(docs) == FOCUS_DOCS:
            break
    spans = []
    for d in docs:
        lo, hi = index.doc_range[d]
        seeds = [c for c in cand if chunks[c]["doc"] == d and p[c] >= RERANK_TAU]
        if len(seeds) < 2:
            seeds = [c for c in cand if chunks[c]["doc"] == d][:2]
        rank_of = {s: r for r, s in enumerate(seeds)}
        merged = []
        for a, b in sorted((max(lo, s - FOCUS_WINDOW), min(hi, s + FOCUS_WINDOW)) for s in seeds):
            if merged and a <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        spans += sorted(merged, key=lambda ab: min(rank_of[s] for s in seeds if ab[0] <= s <= ab[1]))
    parts, used, inside = [], 0, set()
    for a, b in spans:
        idx = list(range(a, b + 1))
        while idx:
            secs = []
            for i in idx:
                if not secs or secs[-1] != chunks[i]["section"]:
                    secs.append(chunks[i]["section"])
            block = (f"[Fragment {len(parts) + 1}] Source: {chunks[a]['title']} › {' / '.join(secs)}\n"
                     + "\n\n".join(chunks[i]["text"] for i in idx))
            n = len(tokenizer.encode(block, add_special_tokens=False)) + 2
            if used + n <= max_tokens:
                break
            idx = idx[:-1]                          # trim the tail of a span that does not fit
        if idx:
            parts.append(block); used += n; inside.update(idx)
    if not parts:
        return build_context(order, index, tokenizer, max_tokens=max_tokens)
    if fill_tokens > max_tokens:
        for d in docs:
            lo, hi = index.doc_range[d]
            runs = []
            for i in range(lo, hi + 1):
                if i in inside:
                    continue
                if runs and runs[-1][-1] == i - 1:
                    runs[-1].append(i)
                else:
                    runs.append([i])
            for idx in runs:
                while idx:
                    secs = []
                    for i in idx:
                        if not secs or secs[-1] != chunks[i]["section"]:
                            secs.append(chunks[i]["section"])
                    block = (f"[Fragment {len(parts) + 1}] Source: {chunks[idx[0]]['title']} › {' / '.join(secs)}\n"
                             + "\n\n".join(chunks[i]["text"] for i in idx))
                    n = len(tokenizer.encode(block, add_special_tokens=False)) + 2
                    if used + n <= fill_tokens:
                        break
                    idx = idx[:-1]
                if not idx:
                    break                           # budget full
                parts.append(block); used += n; inside.update(idx)
        _state["focus_fill"] = used
    _state["focus_docs"] = docs
    return ("Fragments retrieved from the most relevant documents of the corpus (most relevant first):\n\n"
            + "\n\n".join(parts) + "\n\n---\n\nQuestion: ")


def _generate(tokenizer, model, user_content, max_new):
    messages = [
        {"role": "system", "content": _system()},
        {"role": "user", "content": user_content},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    input_len = inputs["input_ids"].shape[-1]
    text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()
    return text, input_len, output.shape[-1] - input_len


_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", re.S)
_UNSAFE = re.compile(r"__|\bopen\s*\(|\bexec\b|\beval\b|\bcompile\b|\binput\s*\(|\bglobals\b|"
                     r"\bgetattr\b|\bsetattr\b|\bdelattr\b|\bvars\s*\(")
_IMPORT_OK = re.compile(r"\s*(import\s+math(\s+as\s+\w+)?|from\s+math\s+import\s+[\w\s,*()]+)\s*(#.*)?")


def _safe_code(code):
    if not code.strip() or _UNSAFE.search(code):
        return False
    for line in code.splitlines():
        if re.search(r"\bimport\b", line.split("#")[0]) and not _IMPORT_OK.fullmatch(line):
            return False
    return True


def run_calc(code):
    """Runs the model's program in a separate, isolated interpreter (killable on timeout).
    Returns its stdout, or None if it is unsafe, fails or prints nothing."""
    if not _safe_code(code):
        return None
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                           timeout=CALC_TIMEOUT_S, cwd=tempfile.gettempdir())
    except Exception:
        return None
    out = r.stdout.strip()
    return out[:1500] if r.returncode == 0 and out else None


def _calc_step(tokenizer, model, user_content):
    """Program-of-thought: the generator writes Python for the calculation, which is run
    so the final answer gets exact arithmetic. None when no calculation is needed."""
    reply, _, _ = _generate(tokenizer, model, user_content + CALC_PROMPT, CALC_MAX_NEW_TOKENS)
    if reply.strip().strip("*`\"' ").upper().startswith("NONE"):
        return None
    m = _CODE_BLOCK.search(reply)
    code = (m.group(1) if m else "").strip()
    out = run_calc(code)
    if out is None:
        return None
    return dict(code=code, out=out)


def _answer(question, corpus_dir, model_id):
    tokenizer, model, index, yes_no = _load(model_id, corpus_dir)

    elapsed = time.time() - _state["t0"]
    if elapsed > HARD_STOP_S:
        return ""
    left = max(1, EXPECTED_QUESTIONS - _state["answered"])
    per_q = (TIME_BUDGET_S - elapsed) / left
    do_rerank = per_q > 20
    do_calc = USE_CALC and per_q > 40
    # ~8 s of rerank + prefill (+ ~15 s for the calculation step), then ~20 tokens/s
    do_evid = USE_EVIDENCE and per_q > 30
    # ~8 s of rerank + prefill (+ ~15 s for the calculation step), then ~20 tokens/s;
    # the evidence tokens come on top (the adaptive clock absorbs them)
    do_notes = USE_NOTES and per_q > 35
    is_dones, cfg = None, {}
    if USE_DOMAIN_ROUTE and index is not None:
        try:
            is_dones = question_is_dones(question, index.first_stage(question), None, index)
        except Exception as e:
            _log(f"domain failed ({e!r})")
        if is_dones is not None:
            cfg = DOMAIN_CFG["DONES" if is_dones else "AI"]
    _state["system"] = SYSTEM_PROMPTS.get(cfg.get("prompt"))
    use_kw = cfg.get("keywords", USE_QE_KEYWORDS)
    do_qe = (use_kw or USE_QE_HYDE) and per_q > 25 and index is not None
    qe_s = (3 * use_kw + 10 * USE_QE_HYDE) * do_qe
    max_new = int(min(MAX_NEW_TOKENS, max(160, (per_q - 8 - 15 * do_calc - 12 * do_notes - qe_s) * 20)))

    context = base_context = ""
    kw = hyde = None
    if do_qe:
        kw, hyde = query_expansion(question, tokenizer, model, use_kw)
        kw = kw if use_kw else None
        _state["qe"] = dict(keywords=kw, hyde=hyde)
    if index is not None:
        try:
            try:
                order, p = rank(question, index, tokenizer, model, yes_no, rerank=do_rerank,
                                keywords=kw, hyde=hyde, views=cfg.get("views", True),
                                rerank_top=cfg.get("rerank_top"))
            except Exception as e:                  # e.g. OOM during the rerank batch
                _log(f"rerank failed ({e!r}); first-stage order")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                order, p = rank(question, index, rerank=False, keywords=kw, hyde=hyde,
                                views=cfg.get("views", True))
            neighbours = NEIGHBOURS_OF_TOP
            if USE_FILTERED_CONTEXT and p:
                # only what the reranker accepted (at least the top RERANK_MIN_KEEP), each with
                # its continuation chunk, instead of filling MAX_CONTEXT_TOKENS
                keep = [c for c in order if p.get(c, 0.0) >= RERANK_TAU]
                order = keep if len(keep) >= RERANK_MIN_KEEP else order[:RERANK_MIN_KEEP]
                neighbours = len(order)
                _state["n_kept"] = len(order)
            # never exceed the generator's window (prompt + question + answer)
            window = getattr(model.config, "max_position_embeddings", None) or 10**9
            reserve = (max(max_new + EVIDENCE_MAX_NEW_TOKENS * do_evid, CALC_MAX_NEW_TOKENS) + 600
                       + (CALC_MAX_NEW_TOKENS + 400) * do_calc + (NOTES_MAX_NEW_TOKENS + 400) * do_notes)
            budget = min(MAX_CONTEXT_TOKENS, window - reserve)
            if USE_DOC_FOCUS and p and (not USE_DOMAIN_ROUTE
                                         or (is_dones if is_dones is not None else question_is_dones(question, order, p, index))
                                             == (FOCUS_DOMAIN == "DONES")):
                fill = min(cfg.get("focus_fill", 0), window - reserve)
                if fill > budget:
                    base_context = build_focus_context(order, p, index, tokenizer, max_tokens=max(500, budget))
                context = build_focus_context(order, p, index, tokenizer, max_tokens=max(500, budget),
                                              fill_tokens=fill)
            else:
                context = build_context(order, index, tokenizer, max_tokens=max(500, budget),
                                        neighbours=neighbours)
        except Exception as e:
            _log(f"retrieval failed ({e!r}); answering without context")
            context = ""
    user = context + question
    if USE_REVERSED_CONTEXT and context:
        user = f"Question: {question}\n\n" + context + question
    calc = None
    if do_calc:
        try:
            calc = _calc_step(tokenizer, model, user)
        except Exception as e:                      # e.g. OOM: just skip the step
            _log(f"calc step failed ({e!r})")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if calc:
            user += CALC_FEEDBACK.format(**calc)
    notes = None
    if do_notes and context:
        try:
            notes, _, _ = _generate(tokenizer, model, user + NOTES_PROMPT, NOTES_MAX_NEW_TOKENS)
        except Exception as e:                      # e.g. OOM: just skip the step
            _log(f"notes step failed ({e!r})")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if notes and notes.strip():
            _state["notes"] = notes
            user += NOTES_FEEDBACK.format(notes=notes.strip(), question=question)
    evid = do_evid and bool(context)
    if evid:
        user += EVIDENCE_PROMPT
    try:
        text, n_in, n_out = _generate(tokenizer, model, user,
                                      max_new + EVIDENCE_MAX_NEW_TOKENS * evid)
        _state["last_raw"] = text
        if evid:
            text, ok = split_evidence(text)
            _state["evid_ok"] = ok
    except Exception as e:                          # e.g. OOM with a long context
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        text = None
        if base_context:                            # submission 9: the long AI context failed -> the usual one
            _log(f"generation failed ({e!r}); retrying with the {MAX_CONTEXT_TOKENS} context")
            try:
                text, n_in, n_out = _generate(tokenizer, model, base_context + question, max_new)
            except Exception as e2:
                e = e2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if text is None:
            _log(f"generation failed ({e!r}); retrying without context")
            text, n_in, n_out = _generate(tokenizer, model, question, min(max_new, 400))
    _state["answered"] += 1
    _log(f"q{_state['answered']} rerank={do_rerank} focus={USE_DOC_FOCUS and bool(_state.pop('focus_docs', None))} vote={_state.pop('dones_vote', '-')} prompt={cfg.get('prompt', 'std')} fill={_state.pop('focus_fill', '-')} qe={'kw' if kw else '-'}{'+hyde' if hyde else ''} calc={'used' if calc else do_calc} notes={bool(notes)} evid={evid} "
         f"max_new={max_new} ctx={n_in} tok out={n_out} tok")
    return text


def answer(question: str, corpus_dir: str, model_id: str) -> str:
    if _state.get("load_failed"):
        return ""
    try:
        out = _answer(question, corpus_dir, model_id)
        return out if isinstance(out, str) else ""
    except Exception as e:
        # an exception would fail the whole submission; one empty answer doesn't
        _log(f"answer failed ({e!r})")
        if model_id not in _cache:                  # the generator itself didn't load: don't retry
            _state["load_failed"] = True
        _state["answered"] += 1
        return ""
