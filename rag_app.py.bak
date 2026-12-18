"""
Knowledge Assistant - single-file Streamlit RAG application.

Install:
    pip install streamlit pypdf python-docx scikit-learn numpy pandas anthropic openai
    pip install sentence-transformers      # optional: enables semantic / hybrid retrieval

Run:
    streamlit run rag_app.py

Features:
    - Upload PDF, DOCX, TXT, MD, CSV, JSON, IPYNB
    - Sentence-aware chunking with overlap (page numbers preserved for PDFs)
    - Hybrid retrieval: semantic embeddings + TF-IDF keyword, fused with reciprocal rank fusion
    - LLM providers: Anthropic, any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, LM Studio),
      or an extractive mode that needs no LLM
    - Streaming answers with numbered citations and expandable source passages
    - Retrieval inspector, library management, transcript export
"""
from __future__ import annotations

import hashlib
import html
import importlib.util
import io
import json
import os
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from typing import Iterator

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
APP_NAME = "Knowledge Assistant"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HAS_ST = importlib.util.find_spec("sentence_transformers") is not None
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv", "json", "ipynb"]

SYSTEM_PROMPT = (
    "You are a precise research assistant. You receive numbered context passages that come from the "
    "user's uploaded documents and/or live web search results. Answer using those passages. Cite "
    "supporting passages inline using their numbers, for example [1] or [2][3]. When passages "
    "conflict, prefer the more recent and more authoritative source and say so. If the passages do "
    "not contain the answer, say so plainly instead of guessing. Reply in the same language the user "
    "asked in (Tamil, English or Tanglish). Keep answers concise and well structured; use short lists "
    "or tables only when they make the answer clearer. Do not use emojis."
)

st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")

CSS = """
<style>
:root{
  --bg:#0a101d; --sidebar:#0d1526; --surface:#111a2d; --surface-2:#172238; --line:#25334f;
  --text:#e8edf7; --muted:#8e9cb8;
  --accent:#7c9cff; --accent-strong:#5b7fff; --accent-soft:rgba(124,156,255,.14);
  --mint:#5eead4; --mint-soft:rgba(94,234,212,.12);
  --h1:#c7d4ff; --h2:#8ff0de;
}
.stApp, [data-testid="stAppViewContainer"]{background:var(--bg);color:var(--text)}
[data-testid="stHeader"]{background:transparent}
#MainMenu, footer{visibility:hidden}
.block-container{padding-top:2.2rem;max-width:1080px}
[data-testid="stSidebar"]{background:var(--sidebar);border-right:1px solid var(--line)}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:#26365a;border-radius:8px}
::-webkit-scrollbar-track{background:transparent}

/* Headings */
.stMarkdown h1,.stMarkdown h2,.stMarkdown h3{color:var(--h1);letter-spacing:-.01em}
.stMarkdown h4,.stMarkdown h5{color:var(--h2);font-weight:600;letter-spacing:-.005em;margin-top:.6rem}
.app-title{font-size:1.85rem;font-weight:700;letter-spacing:-.02em;margin:0;line-height:1.2;color:var(--h1);
  border-left:4px solid var(--accent);padding-left:.8rem}
.app-sub{color:var(--muted);margin:.35rem 0 1rem .95rem;font-size:.95rem}
.side-label{font-size:.82rem;color:var(--h2);margin:1.2rem 0 .3rem;font-weight:600;
  border-left:3px solid var(--mint);padding-left:.5rem}

/* Status chips */
.chips{display:flex;flex-wrap:wrap;gap:.5rem;margin:0 0 1.2rem}
.chip{display:inline-flex;align-items:center;gap:.45rem;border:1px solid var(--line);background:var(--surface);
  border-radius:8px;padding:.22rem .7rem;font-size:.8rem;color:var(--text)}
.chip b{font-weight:650;color:var(--h1)}
.chip .dot{width:7px;height:7px;border-radius:50%;background:#4a5a7a}
.chip.ok{border-color:rgba(94,234,212,.45);background:var(--mint-soft)}
.chip.ok .dot{background:var(--mint)}
.chip.info .dot{background:var(--accent)}

/* Panels */
.panel{border:1px solid var(--line);border-radius:12px;padding:1.2rem 1.35rem;background:var(--surface);margin-bottom:1rem}
.panel h4{margin:0 0 .35rem;font-size:1.05rem;color:var(--h2)}
.panel p{margin:0;color:var(--muted);font-size:.92rem;line-height:1.6}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin:.9rem 0 .2rem}
.step{border:1px solid var(--line);background:var(--surface-2);border-radius:10px;padding:.8rem .9rem}
.step b{display:block;color:var(--h1);font-size:.92rem;margin-bottom:.15rem}
.step span{color:var(--muted);font-size:.82rem;line-height:1.5}
.step i{font-style:normal;display:inline-block;width:1.4rem;height:1.4rem;line-height:1.4rem;text-align:center;
  border-radius:6px;background:var(--accent-soft);color:var(--accent);font-size:.78rem;font-weight:700;margin-bottom:.4rem}
@media (max-width:720px){.steps{grid-template-columns:1fr}}

/* Source cards */
.src{border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:.7rem .9rem;
  margin:.55rem 0;background:var(--surface-2)}
.src-h{display:flex;gap:.6rem;align-items:center;font-size:.86rem;flex-wrap:wrap}
.src-h b{color:var(--h1)}
.src-b{font-size:.84rem;margin-top:.5rem;color:#c3cde2;line-height:1.6}
.badge{background:var(--accent-strong);color:#fff;border-radius:5px;padding:0 .48rem;font-size:.75rem;font-weight:700}
.muted{color:var(--muted);font-size:.78rem}
.right{margin-left:auto}
.meter{height:3px;background:#1d2a45;border-radius:3px;margin-top:.55rem;overflow:hidden}
.meter span{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--mint))}

/* Controls */
.stButton>button,.stDownloadButton>button,.stFormSubmitButton>button{
  background:var(--surface-2);color:var(--text);border:1px solid var(--line);border-radius:9px;transition:border-color .15s,background .15s}
.stButton>button:hover,.stDownloadButton>button:hover,.stFormSubmitButton>button:hover{
  border-color:var(--accent);background:var(--accent-soft);color:#fff}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"],
.stFormSubmitButton>button[kind="primaryFormSubmit"]{background:var(--accent-strong);border-color:var(--accent-strong);color:#fff}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="select"]>div,textarea{
  background:var(--surface-2)!important;border-color:var(--line)!important;color:var(--text)!important}
input{color:var(--text)!important}
[data-testid="stWidgetLabel"] p,label p{color:#b6c2dc}
[data-testid="stSlider"] [role="slider"]{background:var(--accent)!important;box-shadow:none!important}
[data-testid="stSidebar"] form{border:1px solid var(--line);border-radius:12px;background:var(--surface);padding:.8rem}

/* Navigation as segmented control */
[data-testid="stMain"] [role="radiogroup"],section.main [role="radiogroup"]{
  gap:.4rem;background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.3rem;width:fit-content}
[data-testid="stMain"] [role="radiogroup"] label,section.main [role="radiogroup"] label{
  padding:.38rem 1.1rem;border-radius:9px;margin:0;cursor:pointer;border:1px solid transparent}
[data-testid="stMain"] [role="radiogroup"] label>div:first-child,
section.main [role="radiogroup"] label>div:first-child{display:none}
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked),
section.main [role="radiogroup"] label:has(input:checked){background:var(--accent-soft);border-color:var(--accent)}
[data-testid="stMain"] [role="radiogroup"] label:has(input:checked) p,
section.main [role="radiogroup"] label:has(input:checked) p{color:var(--h1);font-weight:600}
hr{border-color:var(--line)!important}

/* Chat */
[data-testid="stChatMessage"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:1rem 1.1rem}
[data-testid="stChatMessage"]:has([data-testid*="User"]){background:var(--surface-2);border-left:3px solid var(--accent)}
[data-testid="stChatMessage"]:has([data-testid*="Assistant"]){border-left:3px solid var(--mint)}
[data-testid="stBottom"]>div{background:var(--bg)}
[data-testid="stChatInput"]{background:var(--surface);border:1px solid var(--line);border-radius:14px}
[data-testid="stChatInput"]:focus-within{border-color:var(--accent)}
[data-testid="stChatInput"] textarea{background:transparent!important}

/* Containers */
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--line)!important;border-radius:10px}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:.85rem 1rem}
[data-testid="stMetricLabel"] p{color:var(--muted)}
[data-testid="stMetricValue"]{color:var(--h1)}
[data-testid="stFileUploaderDropzone"]{background:var(--surface);border:1.5px dashed #3a4f7d;border-radius:12px}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent)}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)}
[data-testid="stAlert"]{border-radius:10px}
</style>
"""

THEME_TOML = """[theme]
base = "dark"
primaryColor = "#7c9cff"
backgroundColor = "#0a101d"
secondaryBackgroundColor = "#111a2d"
textColor = "#e8edf7"
font = "sans serif"
"""


def ensure_theme() -> None:
    """Write a dark Streamlit theme next to the app once so charts and tables match (applies on next start)."""
    try:
        folder = os.path.join(os.getcwd(), ".streamlit")
        path = os.path.join(folder, "config.toml")
        if not os.path.exists(path):
            os.makedirs(folder, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(THEME_TOML)
    except OSError:
        pass


# --------------------------------------------------------------------------------------
# Data structures and state
# --------------------------------------------------------------------------------------
@dataclass
class Chunk:
    idx: int
    source: str
    page: int | None
    text: str


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("docs", {})
    ss.setdefault("messages", [])
    ss.setdefault("removed", set())
    ss.setdefault("index", None)
    ss.setdefault("nav", "Chat")
    ss.setdefault("ingest_errors", {})
    ss.setdefault(
        "params",
        {
            "size": 900,
            "overlap": 150,
            "backend": "hybrid" if HAS_ST else "keyword",
            "embed_model": DEFAULT_EMBED_MODEL,
        },
    )


def go(view: str) -> None:
    st.session_state.nav = view


# --------------------------------------------------------------------------------------
# Document loading and chunking
# --------------------------------------------------------------------------------------
def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if ext == "docx":
        import docx

        doc = docx.Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(None, "\n\n".join(parts))]
    if ext == "csv":
        df = pd.read_csv(io.BytesIO(data))
        rows = [
            "; ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
            for _, row in df.iterrows()
        ]
        return [(None, "\n\n".join(rows))]
    if ext == "ipynb":
        nb = json.loads(data.decode("utf-8", errors="replace"))
        parts = []
        for cell in nb.get("cells", []):
            src = cell.get("source", "")
            src = "".join(src) if isinstance(src, list) else src
            if src.strip():
                parts.append(src)
        return [(None, "\n\n".join(parts))]
    return [(None, data.decode("utf-8", errors="replace"))]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    units = [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if u and u.strip()]
    expanded: list[str] = []
    for u in units:
        if len(u) <= size:
            expanded.append(u)
        else:
            expanded.extend(u[i : i + size] for i in range(0, len(u), size))

    chunks: list[str] = []
    cur: list[str] = []
    length = 0
    for u in expanded:
        if length + len(u) + 1 > size and cur:
            chunks.append(" ".join(cur))
            keep: list[str] = []
            carried = 0
            for s in reversed(cur):
                if carried + len(s) > overlap:
                    break
                keep.insert(0, s)
                carried += len(s) + 1
            cur, length = keep, carried
        cur.append(u)
        length += len(u) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# --------------------------------------------------------------------------------------
# Embeddings and indexing
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model")
def load_embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    model = load_embedder(model_name)
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def build_doc(name, pages, digest, size_bytes, params) -> dict:
    chunks: list[Chunk] = []
    for page, text in pages:
        for piece in split_text(text, params["size"], params["overlap"]):
            chunks.append(Chunk(len(chunks), name, page, piece))
    emb, error = None, None
    if chunks and params["backend"] == "hybrid":
        try:
            emb = embed_texts([c.text for c in chunks], params["embed_model"])
        except Exception as exc:  # model download or runtime failure
            error = f"Semantic embeddings unavailable ({exc}). Using keyword retrieval."
    return {
        "pages": pages,
        "hash": digest,
        "bytes": size_bytes,
        "chunks": chunks,
        "emb": emb,
        "error": error,
        "built": time.time_ns(),
    }


def ingest_files(files) -> None:
    ss = st.session_state
    current = {}
    for f in files:
        data = f.getvalue()
        current[f.name] = (hashlib.sha1(data).hexdigest(), data)
    ss.removed = {h for h in ss.removed if h in {v[0] for v in current.values()}}

    todo = [
        (n, h, d)
        for n, (h, d) in current.items()
        if h not in ss.removed and (n not in ss.docs or ss.docs[n]["hash"] != h)
    ]
    if not todo:
        return
    bar = st.progress(0.0, text="Processing documents")
    for i, (name, digest, data) in enumerate(todo):
        bar.progress(i / len(todo), text=f"Indexing {name}")
        try:
            pages = extract_pages(name, data)
            doc = build_doc(name, pages, digest, len(data), ss.params)
            if not doc["chunks"]:
                ss.ingest_errors[name] = "No extractable text found. Scanned files need OCR first."
                continue
            ss.docs[name] = doc
            ss.ingest_errors.pop(name, None)
        except Exception as exc:
            ss.ingest_errors[name] = f"Could not read file: {exc}"
    bar.empty()


def reindex_all() -> None:
    ss = st.session_state
    docs = ss.docs
    if not docs:
        return
    bar = st.sidebar.progress(0.0, text="Re-indexing")
    for i, (name, d) in enumerate(list(docs.items())):
        docs[name] = build_doc(name, d["pages"], d["hash"], d["bytes"], ss.params)
        bar.progress((i + 1) / len(docs), text=f"Indexed {name}")
    bar.empty()


def remove_doc(name: str) -> None:
    ss = st.session_state
    if name in ss.docs:
        ss.removed.add(ss.docs[name]["hash"])
        del ss.docs[name]


def clear_library() -> None:
    for name in list(st.session_state.docs):
        remove_doc(name)
    st.session_state.messages = []


def get_index() -> dict | None:
    from sklearn.feature_extraction.text import TfidfVectorizer

    ss = st.session_state
    docs = ss.docs
    sig = tuple(sorted((n, d["built"]) for n, d in docs.items()))
    cached = ss.index
    if cached and cached["sig"] == sig:
        return cached
    if not docs:
        ss.index = None
        return None

    chunks: list[Chunk] = []
    embs = []
    dense_ok = True
    for d in docs.values():
        chunks.extend(d["chunks"])
        if d["emb"] is None:
            dense_ok = False
        else:
            embs.append(d["emb"])
    texts = [c.text for c in chunks]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        mat = vec.fit_transform(texts)
    except ValueError:
        vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        mat = vec.fit_transform(texts)

    ss.index = {
        "sig": sig,
        "chunks": chunks,
        "vec": vec,
        "mat": mat,
        "emb": np.vstack(embs) if dense_ok and embs else None,
        "embed_model": ss.params["embed_model"],
    }
    return ss.index


def retrieve(index: dict, query: str, k: int, sem_weight: float) -> list[dict]:
    chunks = index["chunks"]
    lex = (index["mat"] @ index["vec"].transform([query]).T).toarray().ravel()
    dense = None
    if index["emb"] is not None:
        try:
            dense = index["emb"] @ embed_texts([query], index["embed_model"])[0]
        except Exception:
            dense = None

    def ranks(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores)
        r = np.empty(len(scores), dtype=int)
        r[order] = np.arange(len(scores))
        return r

    if dense is not None:
        fused = sem_weight / (60 + ranks(dense)) + (1 - sem_weight) / (60 + ranks(lex))
    else:
        fused = 1.0 / (60 + ranks(lex))

    valid = lex > 0
    if dense is not None:
        valid = valid | (dense > 0.2)

    hits = []
    for i in np.argsort(-fused):
        if not valid[i]:
            continue
        c = chunks[i]
        hits.append(
            {
                "n": len(hits) + 1,
                "source": c.source,
                "page": c.page,
                "text": c.text,
                "score": float(dense[i]) if dense is not None else float(lex[i]),
                "keyword": float(lex[i]),
                "metric": "semantic" if dense is not None else "keyword",
            }
        )
        if len(hits) >= k:
            break
    return hits


# --------------------------------------------------------------------------------------
# LLM providers
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Live web search and photo lookup
# --------------------------------------------------------------------------------------
UA = {"User-Agent": "KnowledgeAssistant/1.0 (streamlit app)"}


def _page_text(url: str, limit: int = 1800) -> str:
    import requests

    try:
        r = requests.get(url, headers=UA, timeout=6)
        if "text/html" not in r.headers.get("content-type", ""):
            return ""
        t = re.sub(r"(?is)<(script|style|noscript|header|footer|nav)[^>]*>.*?</\1>", " ", r.text)
        t = re.sub(r"(?s)<[^>]+>", " ", t)
        return html.unescape(re.sub(r"\s+", " ", t)).strip()[:limit]
    except Exception:
        return ""


def web_search(query: str, k: int = 5) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    results = list(DDGS().text(query, max_results=k))
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda r: _page_text(r.get("href", "")), results[:3])) + [""] * len(results)
    hits = []
    for r, page in zip(results, pages):
        text = (r.get("body") or "").strip()
        if len(page) > len(text):
            text = f"{text} {page}"
        if not text:
            continue
        hits.append(
            {
                "n": 0,
                "source": r.get("title") or r.get("href", "web"),
                "page": None,
                "text": text,
                "score": 0.0,
                "keyword": 0.0,
                "metric": "web",
                "url": r.get("href", ""),
            }
        )
    return hits


IMAGE_RE = re.compile(
    r"(?<!\w)(photo|photos|image|images|picture|pictures|pic|pics|padam|padangal|படம்|புகைப்படம்|போட்டோ|போட்டோஸ்)(?!\w)",
    re.I,
)
FILLER = {
    "show", "me", "give", "send", "generate", "create", "get", "find", "display", "need", "want", "please",
    "pls", "plz", "of", "a", "an", "the", "some", "his", "her", "their", "its", "and", "venum", "vendum",
    "venumnu", "kaattu", "kaatu", "kudu", "kodu", "anuppu", "enaku", "enakku", "naan", "na", "ketta",
    "வேண்டும்", "காட்டு", "கொடு", "எனக்கு", "ஒரு", "இன்",
}


def image_request_subject(q: str) -> str | None:
    if not IMAGE_RE.search(q):
        return None
    words = [
        w for w in re.findall(r"[\w\u0B80-\u0BFF.'-]+", q)
        if w.lower() not in FILLER and not IMAGE_RE.fullmatch(w)
    ]
    return " ".join(words).strip() or None


def find_images(subject: str, limit: int = 3) -> list[dict]:
    import requests

    def call(params: dict) -> list[dict]:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php" if params.pop("_commons", False)
            else "https://en.wikipedia.org/w/api.php",
            params={**params, "action": "query", "format": "json", "formatversion": 2},
            headers=UA,
            timeout=8,
        )
        pages = r.json().get("query", {}).get("pages", [])
        return sorted(pages, key=lambda p: p.get("index", 99))

    out: list[dict] = []
    try:  # best Wikipedia article photo (usually the main portrait)
        for p in call({"generator": "search", "gsrsearch": subject, "gsrlimit": 5,
                       "prop": "pageimages|description", "piprop": "thumbnail", "pithumbsize": 700}):
            th = p.get("thumbnail")
            if th:
                desc = f" - {p['description']}" if p.get("description") else ""
                out.append({
                    "url": th["source"],
                    "caption": p["title"] + desc,
                    "page": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_")),
                })
                break
    except Exception:
        pass
    try:  # more photos from Wikimedia Commons
        for p in call({"_commons": True, "generator": "search", "gsrsearch": subject, "gsrnamespace": 6,
                       "gsrlimit": 8, "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 700}):
            ii = (p.get("imageinfo") or [{}])[0]
            if re.search(r"\.(jpe?g|png|webp)$", ii.get("url", ""), re.I):
                out.append({
                    "url": ii.get("thumburl") or ii["url"],
                    "caption": re.sub(r"^File:|\.\w+$", "", p["title"]),
                    "page": ii.get("descriptionurl", ""),
                })
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out[:limit]


def render_images(images: list[dict]) -> None:
    if not images:
        return
    cols = st.columns(len(images))
    for col, im in zip(cols, images):
        col.image(im["url"], use_container_width=True)
        col.caption(f"[{im['caption']}]({im['page']})" if im.get("page") else im["caption"])


def build_messages(question: str, hits: list[dict], history: list[dict]) -> list[dict]:
    context = "\n\n".join(
        f"[{h['n']}] (source: {h['source']}{', page ' + str(h['page']) if h['page'] else ''}{', ' + h['url'] if h.get('url') else ''})\n{h['text']}"
        for h in hits
    )
    msgs = [{"role": m["role"], "content": m["content"]} for m in history if m["content"].strip()]
    msgs.append({"role": "user", "content": f"Today's date: {date.today():%d %B %Y}\n\nContext:\n{context}\n\nQuestion: {question}"})
    return msgs


def stream_anthropic(msgs: list[dict], cfg: dict) -> Iterator[str]:
    import anthropic

    client = anthropic.Anthropic(api_key=cfg["api_key"])
    with client.messages.stream(
        model=cfg["model"],
        max_tokens=cfg["max_tokens"],
        temperature=cfg["temperature"],
        system=SYSTEM_PROMPT,
        messages=msgs,
    ) as stream:
        for text in stream.text_stream:
            yield text


def stream_openai(msgs: list[dict], cfg: dict) -> Iterator[str]:
    from openai import OpenAI

    client = OpenAI(api_key=cfg["api_key"] or "none", base_url=cfg["base_url"] or None)
    stream = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + msgs,
        temperature=cfg["temperature"],
        max_tokens=cfg["max_tokens"],
        stream=True,
    )
    for event in stream:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def stream_extractive(question: str, hits: list[dict]) -> Iterator[str]:
    terms = {t for t in re.findall(r"\w+", question.lower()) if len(t) > 2}
    lines = ["Most relevant passages (extractive mode, no language model):", ""]
    for h in hits[:4]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", h["text"]) if s.strip()]
        ranked = sorted(sentences, key=lambda s: -len(terms & set(re.findall(r"\w+", s.lower()))))
        best = " ".join(ranked[:2]) if ranked else h["text"][:300]
        lines.append(f"- {best} [{h['n']}]")
    text = "\n".join(lines)
    for i in range(0, len(text), 40):
        yield text[i : i + 40]
        time.sleep(0.005)


def generate(question: str, hits: list[dict], history: list[dict], cfg: dict) -> Iterator[str]:
    if cfg["provider"] == "Extractive only":
        return stream_extractive(question, hits)
    msgs = build_messages(question, hits, history)
    if cfg["provider"] == "Anthropic":
        return stream_anthropic(msgs, cfg)
    return stream_openai(msgs, cfg)


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
def secret_or_env(name: str) -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, "")


def sidebar() -> dict:
    ss = st.session_state
    sb = st.sidebar
    sb.markdown(f"### {APP_NAME}")
    sb.caption("Ask questions grounded in your own documents.")

    sb.markdown('<div class="side-label">Language model</div>', unsafe_allow_html=True)
    provider = sb.selectbox(
        "Provider",
        ["Anthropic", "OpenAI-compatible", "Extractive only"],
        label_visibility="collapsed",
    )
    cfg = {"provider": provider, "api_key": "", "model": "", "base_url": ""}
    if provider == "Anthropic":
        cfg["api_key"] = sb.text_input(
            "API key", value=secret_or_env("ANTHROPIC_API_KEY"), type="password"
        )
        cfg["model"] = sb.text_input("Model", value="claude-sonnet-5-5")
    elif provider == "OpenAI-compatible":
        cfg["base_url"] = sb.text_input(
            "Base URL",
            value="https://api.openai.com/v1",
            help="Examples: http://localhost:11434/v1 (Ollama), https://api.groq.com/openai/v1",
        )
        cfg["api_key"] = sb.text_input(
            "API key", value=secret_or_env("OPENAI_API_KEY"), type="password"
        )
        cfg["model"] = sb.text_input("Model", value="gpt-4o-mini")
    else:
        sb.caption("Returns the best matching sentences from retrieved passages. No API key needed.")

    if provider != "Extractive only":
        cfg["temperature"] = sb.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        cfg["max_tokens"] = sb.slider("Max answer tokens", 256, 4096, 1024, 128)
    else:
        cfg["temperature"], cfg["max_tokens"] = 0.0, 0

    sb.markdown('<div class="side-label">Answer sources</div>', unsafe_allow_html=True)
    cfg["use_web"] = sb.toggle("Search the web (live)", value=True)
    cfg["use_docs"] = sb.toggle("Search my documents", value=True)

    sb.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)
    cfg["top_k"] = sb.slider("Passages per question", 1, 12, 5)
    cfg["sem_weight"] = (
        sb.slider("Semantic weight", 0.0, 1.0, 0.6, 0.05, help="0 = keyword only, 1 = semantic only")
        if ss.params["backend"] == "hybrid"
        else 0.0
    )
    cfg["history"] = sb.slider("Conversation turns remembered", 0, 8, 3)

    sb.markdown('<div class="side-label">Indexing</div>', unsafe_allow_html=True)
    p = ss.params
    with sb.form("indexing"):
        size = st.slider("Chunk size (characters)", 300, 2000, p["size"], 50)
        overlap = st.slider("Chunk overlap (characters)", 0, 400, p["overlap"], 10)
        if HAS_ST:
            backend = st.radio(
                "Retrieval method",
                ["hybrid", "keyword"],
                index=0 if p["backend"] == "hybrid" else 1,
                format_func=lambda x: "Hybrid (semantic and keyword)" if x == "hybrid" else "Keyword (TF-IDF)",
            )
            embed_model = st.text_input("Embedding model", value=p["embed_model"])
        else:
            backend, embed_model = "keyword", p["embed_model"]
            st.caption("Install sentence-transformers to enable semantic retrieval.")
        applied = st.form_submit_button("Apply and re-index", use_container_width=True)
    if applied:
        ss.params = {"size": size, "overlap": min(overlap, size // 2), "backend": backend, "embed_model": embed_model}
        reindex_all()
        st.rerun()

    sb.markdown('<div class="side-label">Session</div>', unsafe_allow_html=True)
    c1, c2 = sb.columns(2)
    if c1.button("Clear chat", use_container_width=True, disabled=not ss.messages):
        ss.messages = []
        st.rerun()
    c2.download_button(
        "Export chat",
        data=transcript_markdown(),
        file_name="conversation.md",
        mime="text/markdown",
        use_container_width=True,
        disabled=not ss.messages,
    )
    return cfg


def transcript_markdown() -> str:
    out = [f"# {APP_NAME} conversation", ""]
    for m in st.session_state.messages:
        out.append(f"## {'Question' if m['role'] == 'user' else 'Answer'}")
        out.append(m["content"])
        if m.get("sources"):
            out.append("")
            out.append("Sources:")
            for s in m["sources"]:
                loc = f", page {s['page']}" if s["page"] else ""
                out.append(f"- [{s['n']}] {s['source']}{loc}")
        out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------------------
def header(cfg: dict) -> None:
    docs = st.session_state.docs
    n_chunks = sum(len(d["chunks"]) for d in docs.values())
    index = st.session_state.index
    method = "Hybrid retrieval" if index and index["emb"] is not None else "Keyword retrieval"
    model = cfg["model"] if cfg["provider"] != "Extractive only" else "Extractive"
    ready = "ok" if docs else ""
    method_cls = "ok" if index else "info"
    st.markdown(
        f'<p class="app-title">{APP_NAME}</p>'
        f'<p class="app-sub">Grounded answers with citations from your document library.</p>'
        f'<div class="chips">'
        f'<span class="chip {ready}"><span class="dot"></span><b>{len(docs)}</b> documents</span>'
        f'<span class="chip {ready}"><span class="dot"></span><b>{n_chunks}</b> passages</span>'
        f'<span class="chip {method_cls}"><span class="dot"></span>{method}</span>'
        f'<span class="chip info"><span class="dot"></span>{html.escape(model or "No model set")}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            loc = f"page {s['page']}" if s["page"] else ("web" if s.get("url") else "document")
            title = html.escape(s["source"])
            if s.get("url"):
                title = f'<a href="{html.escape(s["url"])}" target="_blank" style="color:inherit">{title}</a>'
            is_web = s.get("metric") == "web"
            score_txt = "live web result" if is_web else f'{s["metric"]} score {s["score"]:.2f}'
            meter = (
                ""
                if is_web
                else f'<div class="meter"><span style="width:{max(2, min(100, s["score"] * 100)):.0f}%"></span></div>'
            )
            body = html.escape(s["text"][:700]) + ("..." if len(s["text"]) > 700 else "")
            st.markdown(
                f'<div class="src"><div class="src-h"><span class="badge">{s["n"]}</span>'
                f'<b>{title}</b><span class="muted">{loc}</span>'
                f'<span class="muted right">{score_txt}</span></div>'
                f'<div class="src-b">{body}</div>'
                f'{meter}</div>',
                unsafe_allow_html=True,
            )


def view_chat(cfg: dict) -> None:
    ss = st.session_state
    index = get_index()
    suggestion = None

    if not ss.messages:
        steps = (
            '<div class="steps">'
            '<div class="step"><i>1</i><b>Add documents</b><span>Upload PDFs, Word files, text, CSV or notebooks in the Library.</span></div>'
            '<div class="step"><i>2</i><b>Ask a question</b><span>Retrieval finds the most relevant passages for each question.</span></div>'
            '<div class="step"><i>3</i><b>Verify sources</b><span>Every answer cites numbered passages you can expand and read.</span></div>'
            "</div>"
        )
        if index is None and not cfg["use_web"]:
            st.markdown(
                '<div class="panel"><h4>Start with your documents</h4>'
                "<p>Build a searchable library, then ask questions in plain language.</p>" + steps + "</div>",
                unsafe_allow_html=True,
            )
            st.button("Open Library", on_click=go, args=("Library",), type="primary")
        else:
            st.markdown(
                '<div class="panel"><h4>Ready for questions</h4>'
                "<p>Ask anything about your documents, or start with one of these.</p></div>",
                unsafe_allow_html=True,
            )
            starters = [
                "Summarize the key points across my documents",
                "List the main terms, definitions and figures mentioned",
                "What decisions, risks or open questions are described?",
            ]
            if index is None:
                starters = [
                    "Who is the current Prime Minister of India?",
                    "Latest news about ISRO missions",
                    "Show me a photo of APJ Abdul Kalam",
                ]
            cols = st.columns(len(starters))
            for col, text in zip(cols, starters):
                if col.button(text, use_container_width=True):
                    suggestion = text

    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            render_images(m.get("images", []))
            if m["role"] == "assistant":
                render_sources(m.get("sources", []))
                if m.get("meta"):
                    st.caption(m["meta"])

    prompt = st.chat_input("Ask anything - documents, web, or \"show me a photo of ...\"", disabled=index is None and not cfg["use_web"])
    question = prompt or suggestion
    if question and (index is not None or cfg["use_web"]):
        answer(question, index, cfg)


def answer(question: str, index: dict, cfg: dict) -> None:
    ss = st.session_state
    history = ss.messages[-(cfg["history"] * 2) :] if cfg["history"] else []
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    subject = image_request_subject(question)
    if subject:
        with st.chat_message("assistant"):
            with st.spinner(f"Finding photos of {subject}"):
                images = find_images(subject)
            text = (
                f"Here are photos of **{subject}** (from Wikipedia / Wikimedia Commons)."
                if images
                else f"I could not find photos of {subject}. Try a fuller or more exact name."
            )
            st.markdown(text)
            render_images(images)
        ss.messages.append({"role": "assistant", "content": text, "sources": [], "meta": "", "images": images})
        return

    with st.chat_message("assistant"):
        retrieval_query = question
        prev_users = [m["content"] for m in history if m["role"] == "user"]
        if len(question.split()) < 6 and prev_users:
            retrieval_query = f"{prev_users[-1]} {question}"

        t0 = time.perf_counter()
        hits: list[dict] = []
        with st.spinner("Searching"):
            if index is not None and cfg["use_docs"]:
                hits = retrieve(index, retrieval_query, cfg["top_k"], cfg["sem_weight"])
            if cfg["use_web"]:
                try:
                    hits += web_search(retrieval_query, 5)
                except Exception as exc:
                    st.warning(f"Web search failed: {exc}")
            for i, h in enumerate(hits, 1):
                h["n"] = i
        t1 = time.perf_counter()

        if not hits:
            text = (
                "I could not find passages related to that question in the uploaded documents. "
                "Try rephrasing, or check that the right documents are in the Library."
            )
            st.markdown(text)
            ss.messages.append({"role": "assistant", "content": text, "sources": [], "meta": ""})
            return

        holder = st.empty()
        full = ""
        try:
            if cfg["provider"] != "Extractive only" and not cfg["model"]:
                raise ValueError("Set a model name in the sidebar.")
            if cfg["provider"] == "Anthropic" and not cfg["api_key"]:
                raise ValueError("Enter an Anthropic API key in the sidebar, or switch to Extractive only.")
            for token in generate(question, hits, history, cfg):
                full += token
                holder.markdown(full + "\u258c")
            holder.markdown(full)
        except Exception as exc:
            holder.empty()
            st.error(f"Generation failed: {exc}")
            full = full or "Generation failed. Check the model settings in the sidebar."
        t2 = time.perf_counter()

        meta = f"Retrieved {len(hits)} passages in {(t1 - t0) * 1000:.0f} ms. Answered in {t2 - t1:.1f} s."
        render_sources(hits)
        st.caption(meta)
        ss.messages.append({"role": "assistant", "content": full, "sources": hits, "meta": meta})


def view_library() -> None:
    ss = st.session_state
    files = st.file_uploader(
        "Add documents",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        help="PDF, DOCX, TXT, MD, CSV, JSON and IPYNB are supported.",
        key="uploader",
    )
    if files:
        ingest_files(files)

    for name, msg in list(ss.ingest_errors.items()):
        st.warning(f"{name}: {msg}")
    for name, d in ss.docs.items():
        if d.get("error"):
            st.info(f"{name}: {d['error']}")
            break

    if not ss.docs:
        st.markdown(
            '<div class="panel"><h4>No documents yet</h4>'
            "<p>Files you add are split into passages and indexed in memory for this session.</p></div>",
            unsafe_allow_html=True,
        )
        return

    st.markdown("#### Library")
    for name, d in list(ss.docs.items()):
        with st.container(border=True):
            c1, c2, c3, c4, c5 = st.columns([4, 1.2, 1.2, 1.4, 1.2])
            c1.markdown(f"**{name}**")
            pages = len(d["pages"])
            c2.caption(f"{pages} page{'s' if pages != 1 else ''}" if name.lower().endswith(".pdf") else "text")
            c3.caption(f"{len(d['chunks'])} passages")
            c4.caption(f"{d['bytes'] / 1024:.0f} KB")
            c5.button("Remove", key=f"rm_{name}", on_click=remove_doc, args=(name,), use_container_width=True)
    st.button("Remove all documents", on_click=clear_library)


def view_inspector(cfg: dict) -> None:
    ss = st.session_state
    index = get_index()
    if index is None:
        st.markdown(
            '<div class="panel"><h4>Nothing to inspect</h4>'
            "<p>Add documents in the Library to test retrieval and review corpus statistics.</p></div>",
            unsafe_allow_html=True,
        )
        return

    chunks = index["chunks"]
    lengths = [len(c.text) for c in chunks]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(ss.docs))
    m2.metric("Passages", len(chunks))
    m3.metric("Average passage length", f"{int(np.mean(lengths))} chars")
    m4.metric("Vocabulary", f"{len(index['vec'].vocabulary_):,}")

    counts = pd.DataFrame(
        {"Passages": [len(d["chunks"]) for d in ss.docs.values()]}, index=list(ss.docs.keys())
    )
    st.markdown("#### Passages per document")
    st.bar_chart(counts, height=220, color="#7c9cff")

    st.markdown("#### Test retrieval")
    query = st.text_input("Query", placeholder="Type a query to see ranked passages and scores")
    if query:
        t0 = time.perf_counter()
        hits = retrieve(index, query, max(cfg["top_k"], 8), cfg["sem_weight"])
        elapsed = (time.perf_counter() - t0) * 1000
        st.caption(f"{len(hits)} results in {elapsed:.0f} ms")
        if hits:
            df = pd.DataFrame(
                [
                    {
                        "Rank": h["n"],
                        "Document": h["source"],
                        "Page": h["page"] if h["page"] else "",
                        "Score": round(h["score"], 3),
                        "Keyword": round(h["keyword"], 3),
                        "Preview": h["text"][:160].replace("\n", " "),
                    }
                    for h in hits
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
            render_sources(hits)
        else:
            st.info("No passages matched this query.")


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def main() -> None:
    ensure_theme()
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    cfg = sidebar()
    get_index()
    header(cfg)

    st.radio(
        "Workspace",
        ["Chat", "Library", "Inspector"],
        key="nav",
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    view = st.session_state.nav
    if view == "Chat":
        view_chat(cfg)
    elif view == "Library":
        view_library()
    else:
        view_inspector(cfg)


main()