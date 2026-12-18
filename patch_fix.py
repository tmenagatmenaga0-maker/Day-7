"""
Usage:  python patch_rag.py rag_app.py
Adds (1) live web search for every question and (2) photo lookup ("show me a photo of ...").
A backup is saved as rag_app.py.bak. Needs:  pip install requests ddgs
"""
import shutil
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "rag_app.py"
src = open(path, encoding="utf-8").read()
shutil.copy(path, path + ".bak")


def rep(old: str, new: str) -> None:
    global src
    assert src.count(old) == 1, f"Patch target not found exactly once:\n{old[:90]}"
    src = src.replace(old, new)


# 1. imports ---------------------------------------------------------------------------
rep(
    "import time\nfrom dataclasses import dataclass\n",
    "import time\nimport urllib.parse\nfrom concurrent.futures import ThreadPoolExecutor\n"
    "from dataclasses import dataclass\nfrom datetime import date\n",
)

# 2. system prompt ---------------------------------------------------------------------
start = src.index("SYSTEM_PROMPT = (")
end = src.index('st.set_page_config')
src = src[:start] + '''SYSTEM_PROMPT = (
    "You are a precise research assistant. You receive numbered context passages that come from the "
    "user's uploaded documents and/or live web search results. Answer using those passages. Cite "
    "supporting passages inline using their numbers, for example [1] or [2][3]. When passages "
    "conflict, prefer the more recent and more authoritative source and say so. If the passages do "
    "not contain the answer, say so plainly instead of guessing. Reply in the same language the user "
    "asked in (Tamil, English or Tanglish). Keep answers concise and well structured; use short lists "
    "or tables only when they make the answer clearer. Do not use emojis."
)

''' + src[end:]

# 3. web search + image search helpers -------------------------------------------------
NEW_BLOCK = r'''# --------------------------------------------------------------------------------------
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


'''
rep(
    "def build_messages(question: str, hits: list[dict], history: list[dict]) -> list[dict]:",
    NEW_BLOCK + "def build_messages(question: str, hits: list[dict], history: list[dict]) -> list[dict]:",
)

# 4. include URL + today's date in the LLM context -------------------------------------
rep(
    r'''f"[{h['n']}] (source: {h['source']}{', page ' + str(h['page']) if h['page'] else ''})\n{h['text']}"''',
    r'''f"[{h['n']}] (source: {h['source']}{', page ' + str(h['page']) if h['page'] else ''}{', ' + h['url'] if h.get('url') else ''})\n{h['text']}"''',
)
rep(
    r'''f"Context:\n{context}\n\nQuestion: {question}"''',
    r'''f"Today's date: {date.today():%d %B %Y}\n\nContext:\n{context}\n\nQuestion: {question}"''',
)

# 5. sidebar toggles -------------------------------------------------------------------
rep(
    """    sb.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)\n""",
    """    sb.markdown('<div class="side-label">Answer sources</div>', unsafe_allow_html=True)
    cfg["use_web"] = sb.toggle("Search the web (live)", value=True)
    cfg["use_docs"] = sb.toggle("Search my documents", value=True)

    sb.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)\n""",
)

# 6. chat view works without documents when web search is on ---------------------------
rep("        if index is None:\n            st.markdown(\n                '<div class=\"panel\"><h4>Start with",
    "        if index is None and not cfg[\"use_web\"]:\n            st.markdown(\n                '<div class=\"panel\"><h4>Start with")
rep(
    "            cols = st.columns(len(starters))",
    """            if index is None:
                starters = [
                    "Who is the current Prime Minister of India?",
                    "Latest news about ISRO missions",
                    "Show me a photo of APJ Abdul Kalam",
                ]
            cols = st.columns(len(starters))""",
)
rep(
    """            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("sources", []))""",
    """            st.markdown(m["content"])
            render_images(m.get("images", []))
            if m["role"] == "assistant":
                render_sources(m.get("sources", []))""",
)
rep(
    'st.chat_input("Ask a question about your documents", disabled=index is None)',
    'st.chat_input("Ask anything - documents, web, or \\"show me a photo of ...\\"", disabled=index is None and not cfg["use_web"])',
)
rep(
    "    if question and index is not None:\n        answer(question, index, cfg)",
    '    if question and (index is not None or cfg["use_web"]):\n        answer(question, index, cfg)',
)

# 7. answer(): photo branch + web retrieval -------------------------------------------
rep(
    """        st.markdown(question)

    with st.chat_message("assistant"):
        retrieval_query = question""",
    """        st.markdown(question)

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
        retrieval_query = question""",
)
rep(
    """        with st.spinner("Searching documents"):
            hits = retrieve(index, retrieval_query, cfg["top_k"], cfg["sem_weight"])
        t1 = time.perf_counter()""",
    """        hits: list[dict] = []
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
        t1 = time.perf_counter()""",
)

# 8. source cards: show links for web results ------------------------------------------
rep(
    '''            loc = f"page {s['page']}" if s["page"] else "document"''',
    """            loc = f"page {s['page']}" if s["page"] else ("web" if s.get("url") else "document")
            title = html.escape(s["source"])
            if s.get("url"):
                title = f'<a href="{html.escape(s["url"])}" target="_blank" style="color:inherit">{title}</a>'
            is_web = s.get("metric") == "web"
            score_txt = "live web result" if is_web else f'{s["metric"]} score {s["score"]:.2f}'
            meter = (
                ""
                if is_web
                else f'<div class="meter"><span style="width:{max(2, min(100, s["score"] * 100)):.0f}%"></span></div>'
            )""",
)
rep("""f'<b>{html.escape(s["source"])}</b><span class="muted">{loc}</span>'""",
    """f'<b>{title}</b><span class="muted">{loc}</span>'""")
rep("""f'<span class="muted right">{s["metric"]} score {s["score"]:.2f}</span></div>'""",
    """f'<span class="muted right">{score_txt}</span></div>'""")
rep(
    """f'<div class="meter"><span style="width:{max(2, min(100, s["score"] * 100)):.0f}%"></span></div></div>',""",
    """f'{meter}</div>',""",
)

open(path, "w", encoding="utf-8").write(src)
print(f"Done. Patched {path} (backup: {path}.bak)")