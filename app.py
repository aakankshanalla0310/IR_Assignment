"""
Information Retrieval - Assignment 1 : end-to-end Streamlit application
Run:  streamlit run app.py
"""


import os, glob, json, hashlib, random, time
import pandas as pd
import streamlit as st
import ir_core as ir

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="IR Assignment 1 - End-to-end IR system", page_icon="🔎", layout="wide")

# ------------------------------------------------------------------ helpers
def show(df, target=None, **kw):
    """st.dataframe that works on both old and new Streamlit versions."""
    t = target if target is not None else st
    try:
        t.dataframe(df, width="stretch", hide_index=kw.pop("hide_index", True), **kw)
    except TypeError:
        t.dataframe(df, use_container_width=True, hide_index=True)

def code_block(text):
    try: st.code(text, language=None, wrap_lines=True)
    except TypeError: st.code(text, language=None)

def memo(key, fn):
    """Per-session cache of experiment results (key must contain corpus + parameters)."""
    m = st.session_state.setdefault("memo", {})
    if key not in m: m[key] = fn()
    return m[key]

def store(name, value):
    st.session_state.setdefault("R", {})[name] = value
    return value

def R(name): return st.session_state.get("R", {}).get(name)

@st.cache_resource(show_spinner=False)
def get_bundle(corpus_key, cfg, _docs):
    return ir.Bundle(_docs, cfg)

@st.cache_resource(show_spinner=False)
def get_corrector(corpus_key, k, _docs):
    surf = get_bundle(corpus_key, ir.PrepConfig(True, "split", False, "none"), _docs)
    df = {t: len(p) for t, p in surf.inv.items()}
    sc = ir.SpellCorrector(list(surf.inv), df, k)
    return surf, sc, ir.Permuterm(list(surf.inv)), sc.kg

def snippet(text, query, n=170):
    low = text.lower(); pos = -1
    for w in query.lower().split():
        w = w.strip("*?\"'")
        if len(w) > 2 and (p := low.find(w)) != -1: pos = p; break
    s = max(0, pos - 40) if pos >= 0 else 0
    return ("…" if s else "") + " ".join(text[s:s + n].split()) + "…"


def run_tolerance(SC, SURF, B, QUERIES, n_typo):
    sp_df, cases, avg_c = ir.spelling_experiment(SC, n_typo, 7, 2)
    e2e = []
    if QUERIES:
        for seed in (1, 2, 3):
            rnd = random.Random(seed); aps = {"clean": [], "typo": [], "corrected": []}
            for q, rel in QUERIES.items():
                ws = ir.tokenize(q.lower()); cand = [i for i, w in enumerate(ws) if len(w) >= 5 and w not in ir.STOPWORDS]
                if not cand: continue
                i = rnd.choice(cand); m, _ = ir.perturb(ws[i], rnd); tq = ws.copy(); tq[i] = m
                fixed = []
                for w in tq:
                    sug = SC.kgram(w, 2)[0] if (w not in SURF.inv and w not in ir.STOPWORDS) else []
                    fixed.append(sug[0][0] if sug else w)
                for name, qq in (("clean", ws), ("typo", tq), ("corrected", fixed)):
                    ranked = [d for d, _ in B.ranker.tfidf(B.q(" ".join(qq)), 20)]
                    aps[name].append(ir.average_precision(ranked, rel))
            e2e.append({k: sum(v) / len(v) for k, v in aps.items()})
    return {"spelling": sp_df, "n": len(cases), "avg_cand": avg_c,
            "e2e": pd.DataFrame(e2e).mean().to_dict() if e2e else None, "examples": cases[:12]}

# ------------------------------------------------------------------ sidebar : data + options
st.sidebar.title("🔎 IR System")
st.sidebar.header("1 · Dataset")
src = st.sidebar.radio("Data source", ["Upload files", "Use bundled sample dataset (50 docs)"], index=0)
files = []
if src == "Upload files":
    ups = st.sidebar.file_uploader("Upload documents (txt, pdf, docx, xlsx, csv, md)", type=ir.SUPPORTED, accept_multiple_files=True)
    files = [(u.name, u.getvalue()) for u in ups]
else:
    for p in sorted(glob.glob(os.path.join(HERE, "dataset", "*"))):
        if p.rsplit(".", 1)[-1].lower() in ir.SUPPORTED:
            files.append((os.path.basename(p), open(p, "rb").read()))

st.sidebar.header("2 · Preprocessing options")
lower = st.sidebar.checkbox("Lowercasing", True)
hyph = st.sidebar.radio("Hyphen handling", ["split", "merge", "keep"], index=0,
                        help="split: multi-core → multi, core | merge: multicore | keep: multi-core")
stop = st.sidebar.checkbox("Stop-word removal", True)
norm = st.sidebar.radio("Normalization", ["none", "stem", "lemma"], index=1,
                        format_func=lambda x: {"none": "None", "stem": "Stemming (Porter)", "lemma": "Lemmatization (WordNet)"}[x])
if norm == "lemma" and not ir.HAVE_WORDNET:
    st.sidebar.warning("WordNet data not available – lemmatization falls back to identity.")
CFG = ir.PrepConfig(lower, hyph, stop, norm)

st.title("Information Retrieval – End-to-End System")
st.caption("Upload → preprocess → index → search → phrase queries → BST vs B-Tree dictionary → tolerant retrieval → inferences")

if not files:
    st.info("👈 Upload at least 50 documents (txt / pdf / docx / xlsx / csv …) in the sidebar, or choose the bundled sample dataset.")
    st.stop()

with st.spinner("Reading documents and building indexes …"):
    DOCS = ir.load_docs(files)
    CKEY = hashlib.md5("|".join(f"{d.name}:{len(d.text)}" for d in DOCS).encode()).hexdigest()[:10]
    B = get_bundle(CKEY, CFG, DOCS)
DN = {d.id: d.name for d in DOCS}
NAME2ID = {d.name: d.id for d in DOCS}

st.sidebar.success(f"{len(DOCS)} documents · vocabulary {len(B.inv)} terms")
if len(DOCS) < 50:
    st.sidebar.warning("The assignment requires at least 50 documents.")

st.sidebar.header("3 · Relevance judgments")
default_gt = os.path.join(HERE, "ground_truth.json")
gt_default = open(default_gt).read() if os.path.exists(default_gt) and any(n in NAME2ID for n in json.load(open(default_gt)).get(next(iter(json.load(open(default_gt)))), [])) else "{}"
with st.sidebar.expander("Edit queries + relevant documents (JSON)"):
    gt_text = st.text_area('{"query": ["file1.txt", "file2.pdf"], …}', gt_default, height=200, key=f"gt_{CKEY}")
try:
    GT_RAW = json.loads(gt_text)
except Exception as e:
    GT_RAW = {}; st.sidebar.error(f"Invalid JSON: {e}")
QUERIES = {q: {NAME2ID[n] for n in v if n in NAME2ID} for q, v in GT_RAW.items()}
QUERIES = {q: r for q, r in QUERIES.items() if r}
st.sidebar.caption(f"{len(QUERIES)} judged queries loaded")

tabs = st.tabs(["A · Documents & Search", "B1 · Preprocessing & Index", "B2 · Stemming vs Lemmatization",
                "C · Phrase queries", "D · BST vs B-Tree", "E · Tolerant retrieval", "G · Inferences"])

# =================================================================== A : documents + search
with tabs[0]:
    st.subheader("Uploaded document collection")
    meta = pd.DataFrame([{"id": d.id, "file": d.name, "type": d.ext, "size (KB)": round(d.size / 1024, 1),
                          "words": len(d.text.split()), "characters": len(d.text)} for d in DOCS])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(DOCS)); c2.metric("File types", meta["type"].nunique())
    c3.metric("Total words", int(meta["words"].sum())); c4.metric("Vocabulary (current pipeline)", len(B.inv))
    show(meta)
    sel = st.selectbox("View a document", [d.name for d in DOCS])
    st.text_area("Extracted text", DOCS[NAME2ID[sel]].text, height=170, disabled=True)

    st.subheader("Search")
    qcol, mcol, kcol = st.columns([3, 2, 1])
    query = qcol.text_input("Enter a query", "retrieving documents ranked by relevance")
    model = mcol.selectbox("Retrieval model", ["TF-IDF (cosine)", "BM25", "Boolean AND", "Boolean OR"])
    topk = kcol.slider("Top-k", 1, 20, 10)
    qterms = B.q(query)
    st.markdown(f"**Pipeline:** `{CFG.label()}`  →  **processed query terms:** `{qterms}`")
    if qterms:
        if model.startswith("Boolean"):
            hits = B.ranker.boolean(qterms, "AND" if "AND" in model else "OR")
            rows = [{"doc": DN[d], "type": DOCS[d].ext, "terms matched": sum(1 for t in set(qterms) if d in B.inv.get(t, {})),
                     "snippet": snippet(DOCS[d].text, query)} for d in hits]
            rows.sort(key=lambda r: -r["terms matched"]); st.write(f"{len(rows)} documents match")
            show(pd.DataFrame(rows).head(topk) if rows else pd.DataFrame(columns=["doc"]))
        else:
            res = B.ranker.tfidf(qterms, topk) if model.startswith("TF") else B.ranker.bm25(qterms, topk)
            show(pd.DataFrame([{"rank": i, "doc": DN[d], "type": DOCS[d].ext, "score": round(s, 4),
                                "snippet": snippet(DOCS[d].text, query)} for i, (d, s) in enumerate(res, 1)]))
            if not res: st.warning("No document contains any of the query terms.")
    else:
        st.warning("The query became empty after preprocessing (all stop-words?).")

# =================================================================== B1 : preprocessing
with tabs[1]:
    st.subheader("Effect of each preprocessing step")
    ccol, tcol = st.columns([1, 2])
    src_doc = ccol.selectbox("Document to trace", ["(custom text)"] + [d.name for d in DOCS], index=1)
    default_text = "State-of-the-art search engines weren't built overnight; they're running multi-core indexing jobs."
    text = tcol.text_area("Text", default_text if src_doc == "(custom text)" else DOCS[NAME2ID[src_doc]].text[:600], height=110)
    stages = ir.preprocess_trace(text, CFG)
    prev = None
    for name, toks in stages.items():
        with st.expander(f"{name}  —  {len(toks)} tokens", expanded=name.startswith(("1", "5"))):
            code_block(" | ".join(toks) if toks else "(empty)")
            if prev is not None:
                removed = [t for t in prev if t not in toks] if len(toks) < len(prev) else []
                changed = [(a, b) for a, b in zip(prev, toks) if a != b] if len(toks) == len(prev) else []
                if removed: st.caption("Removed: " + ", ".join(sorted(set(removed))))
                if changed: st.caption("Changed: " + ", ".join(f"{a}→{b}" for a, b in changed[:25]))
        prev = toks

    st.subheader("Corpus-level effect of the pipeline (tokens & vocabulary)")
    agg = {}
    for d in DOCS:
        for i, (nm, toks) in enumerate(ir.preprocess_trace(d.text, CFG).items()):
            a = agg.setdefault(nm, [0, set()]); a[0] += len(toks); a[1].update(toks)
    show(pd.DataFrame([{"stage": k, "total tokens": v[0], "distinct terms (vocabulary)": len(v[1])} for k, v in agg.items()]))

    st.subheader("Inverted index  (term → document frequency, postings with term frequency)")
    f1, f2 = st.columns([2, 1])
    flt = f1.text_input("Filter terms (substring)", "retriev")
    nrows = f2.slider("Rows", 5, 100, 25)
    rows = [{"term": t, "df": len(p), "cf": sum(p.values()),
             "postings  doc(tf)": ", ".join(f"{DN[d].split('_')[0]}({tf})" for d, tf in p.items())}
            for t, p in B.inv.items() if flt.lower() in t]
    st.caption(f"{len(rows)} matching terms · index built in {B.t_inv*1000:.1f} ms · preprocessing took {B.t_prep*1000:.0f} ms")
    show(pd.DataFrame(rows).head(nrows))
    top = pd.DataFrame(sorted(((t, len(p)) for t, p in B.inv.items()), key=lambda x: -x[1])[:15], columns=["term", "df"]).set_index("term")
    st.bar_chart(top, y="df")

    st.subheader("Which preprocessing step improves retrieval quality?  (ablation with relevance judgments)")
    if not QUERIES: st.info("Add relevance judgments in the sidebar to run this experiment.")
    else:
        abl_model = st.radio("Ranking model", ["tfidf", "bm25"], horizontal=True, key="abl_m")
        steps = [("0. Raw tokens (case-sensitive, hyphen kept, no stop-word removal)", ir.PrepConfig(False, "keep", False, "none")),
                 ("1. + Lowercasing", ir.PrepConfig(True, "keep", False, "none")),
                 ("2. + Hyphen splitting", ir.PrepConfig(True, "split", False, "none")),
                 ("3. + Stop-word removal", ir.PrepConfig(True, "split", True, "none")),
                 ("4a. + Stemming", ir.PrepConfig(True, "split", True, "stem")),
                 ("4b. + Lemmatization (instead of stemming)", ir.PrepConfig(True, "split", True, "lemma"))]
        def run_abl():
            out = []
            for nm, c in steps:
                s, _ = ir.evaluate(get_bundle(CKEY, c, DOCS), QUERIES, abl_model, 5)
                out.append({"pipeline": nm, "vocabulary": s["vocab_size"], "P@5": s["P@5"], "R@5": s["R@5"], "MAP": s["MAP"], "nDCG@5": s["nDCG@5"], "MRR": s["MRR"]})
            return pd.DataFrame(out)
        abl = store("ablation", memo(("abl", CKEY, abl_model, json.dumps(GT_RAW, sort_keys=True)), run_abl))
        show(abl.round(3)); st.bar_chart(abl.set_index("pipeline")[["MAP", "nDCG@5"]])
        gains = abl["MAP"].diff().iloc[1:5]
        best = abl.loc[gains.idxmax(), "pipeline"]
        st.success(f"**Inference:** the largest single MAP gain comes from **{best}** (ΔMAP = {gains.max():+.3f}). "
                   f"Going from raw tokens to the best pipeline raises MAP from {abl['MAP'].iloc[0]:.3f} to {abl['MAP'].max():.3f} "
                   f"and shrinks the vocabulary from {abl['vocabulary'].iloc[0]} to {abl['vocabulary'].min()} terms.")

# =================================================================== B2 : stem vs lemma
with tabs[2]:
    st.subheader("Stemming vs Lemmatization – retrieval quality comparison")
    if not QUERIES: st.info("Add relevance judgments in the sidebar to run this experiment.")
    else:
        c1, c2 = st.columns(2)
        sl_model = c1.radio("Ranking model", ["tfidf", "bm25"], horizontal=True, key="sl_m")
        sl_k = c2.slider("Cut-off k for P@k / R@k / nDCG@k", 1, 10, 5)
        st.caption(f"Other options follow the sidebar: lowercase={lower}, hyphen={hyph}, stop-words={stop}. Only the normalization changes.")
        res, per_q = {}, {}
        for nm in ("none", "stem", "lemma"):
            b = get_bundle(CKEY, ir.PrepConfig(lower, hyph, stop, nm), DOCS)
            s, dfq = ir.evaluate(b, QUERIES, sl_model, sl_k); s["prep time (ms)"] = b.t_prep * 1000
            res[nm] = s; per_q[nm] = dfq
        cmp_df = pd.DataFrame(res).T.rename(index={"none": "No normalization", "stem": "Stemming (Porter)", "lemma": "Lemmatization (WordNet)"})
        cmp_df.index.name = "method"; cmp_df = cmp_df.reset_index()
        store("stemlemma", {"table": cmp_df, "per_q": per_q, "k": sl_k})
        show(cmp_df.round(3))
        st.bar_chart(cmp_df.set_index("method")[["MAP", f"nDCG@{sl_k}", f"R@{sl_k}", "MRR"]])

        st.markdown("**Per-query Average Precision**")
        pq = pd.DataFrame({"query": per_q["none"]["query"], "AP none": per_q["none"]["AP"], "AP stem": per_q["stem"]["AP"], "AP lemma": per_q["lemma"]["AP"]})
        pq["winner"] = pq.apply(lambda r: "tie" if abs(r["AP stem"] - r["AP lemma"]) < 1e-9 else ("stemming" if r["AP stem"] > r["AP lemma"] else "lemmatization"), axis=1)
        show(pq.round(3))
        wc = pq["winner"].value_counts().to_dict()
        st.write("Queries won →", ", ".join(f"{k}: {v}" for k, v in wc.items()))

        st.markdown("**Conflation behaviour** (surface words → index term)")
        surface, groups = ir.conflation_report(DOCS, CFG)
        g1, g2 = st.columns(2)
        g1.metric("Surface vocabulary", len(surface))
        g1.metric("Terms after stemming", len(set(ir.stem_word(w) for w in surface)))
        g2.metric("Terms after lemmatization", len(set(ir.lemma_word(w) for w in surface)))
        g2.metric("Words merged only by stemming", sum(len(v) for k, v in groups["stem"].items() if len({ir.lemma_word(w) for w in v}) > 1))
        ex = [{"stem": k, "words merged by stemming": ", ".join(v), "distinct lemmas": ", ".join(sorted({ir.lemma_word(w) for w in v}))}
              for k, v in groups["stem"].items() if len({ir.lemma_word(w) for w in v}) > 1]
        st.caption("Groups that the stemmer merges but the lemmatizer keeps apart (derivational merges – helpful for recall, risky for precision):")
        show(pd.DataFrame(ex).head(25))
        s, l, n0 = res["stem"], res["lemma"], res["none"]
        better = "stemming" if s["MAP"] > l["MAP"] else ("lemmatization" if l["MAP"] > s["MAP"] else "neither (tie)")
        st.success(f"**Conclusion:** on this collection **{better}** is more suitable — MAP {s['MAP']:.3f} (stem) vs {l['MAP']:.3f} (lemma) vs {n0['MAP']:.3f} (none); "
                   f"nDCG@{sl_k} {s[f'nDCG@{sl_k}']:.3f} vs {l[f'nDCG@{sl_k}']:.3f}; vocabulary {s['vocab_size']} vs {l['vocab_size']}. "
                   "Stemming also merges derivational variants (retrieve / retrieval / retrieving → retriev), which raises recall for short topical queries, "
                   "and it is faster because it needs no dictionary or POS lookup. Lemmatization keeps terms readable and avoids over-stemming, "
                   "so it would be preferred if precision on ambiguous words mattered more, or if the index terms must be human-readable.")

# =================================================================== C : phrase queries
with tabs[3]:
    st.subheader("Phrase queries: Biword index vs Positional index")
    keep_stop = st.checkbox("Keep stop-words inside the phrase indexes (recommended for phrases like “state of the art”)", True)
    PCFG = ir.PrepConfig(lower, hyph, (False if keep_stop else stop), norm)
    PB = get_bundle(CKEY, PCFG, DOCS)
    st.caption(f"Phrase pipeline: `{PCFG.label()}`. Positions are token offsets in the processed token stream.")
    presets = ["search engine optimization", "machine learning models", "information retrieval system", "inverted index", "state-of-the-art representations", "(custom)"]
    pc1, pc2 = st.columns([1, 2])
    pre = pc1.selectbox("Example phrase", presets)
    phrase = pc2.text_input("Phrase query", "" if pre == "(custom)" else pre)
    terms = PB.q(phrase)
    st.markdown(f"Phrase terms after preprocessing: `{terms}`")
    if len(terms) >= 2:
        bw = ir.biword_search(PB.bi, terms); ps = ir.positional_search(PB.pos, terms)
        i1, i2 = st.columns(2)
        with i1:
            st.markdown("**Biword index representation** (bi-word → postings)")
            show(pd.DataFrame([{"biword": f"{a} {b}", "df": len(PB.bi.get(f'{a} {b}', [])), "docs": ", ".join(DN[d].split('_')[0] for d in PB.bi.get(f"{a} {b}", []))}
                               for a, b in zip(terms, terms[1:])]))
            st.caption(f"Biword dictionary size: {len(PB.bi)} entries (built in {PB.t_bi*1000:.1f} ms)")
        with i2:
            st.markdown("**Positional index representation** (term → doc: positions)")
            show(pd.DataFrame([{"term": t, "df": len(PB.pos.get(t, {})),
                                "postings": "; ".join(f"{DN[d].split('_')[0]}: {p}" for d, p in list(PB.pos.get(t, {}).items())[:6]) + (" …" if len(PB.pos.get(t, {})) > 6 else "")} for t in terms]))
            st.caption(f"Positional dictionary: {len(PB.pos)} terms, {sum(len(p) for v in PB.pos.values() for p in v.values())} position entries (built in {PB.t_pos*1000:.1f} ms)")
        r1, r2 = st.columns(2)
        r1.markdown(f"**Result using biword index** — {len(bw)} document(s)"); r1.write(", ".join(DN[d] for d in bw) or "—")
        r2.markdown(f"**Result using positional index** — {len(ps)} document(s)"); r2.write(", ".join(f"{DN[d]} @ {p}" for d, p in ps.items()) or "—")
        fps = [d for d in bw if d not in ps]; fns = [d for d in ps if d not in bw]
        if fps:
            st.error(f"⚠️ {len(fps)} false positive(s) from the biword index: documents containing every biword but NOT the phrase.")
            for d in fps:
                st.write(f"**{DN[d]}** — biword positions: " + "; ".join(f"`{b}` at {p}" for b, p in ir.explain_false_positive(PB.pos, terms, d)))
                st.caption(snippet(DOCS[d].text, phrase, 300))
        else:
            st.success("Both indexes return the same documents for this phrase (no false positives).")
        if len(terms) == 2:
            st.info("For 2-word phrases a biword index is exact; false positives can only appear for phrases of 3+ terms, because the biword index only checks that overlapping pairs occur *somewhere* in the document.")
    elif len(terms) == 1: st.warning("Enter a phrase with at least two terms.")

    st.markdown("### Batch comparison")
    default_ph = "search engine optimization\nmachine learning models\ninformation retrieval system\ninverted index\nsearch engine\ndeep learning models\nbinary search trees\nstate-of-the-art representations\nweb search engine\nquery optimization step"
    plist = [p.strip() for p in st.text_area("Phrases (one per line)", default_ph, height=140).splitlines() if p.strip()]
    rows = []
    for ph in plist:
        t = PB.q(ph)
        if len(t) < 2: continue
        bwd = ir.biword_search(PB.bi, t); psd = ir.positional_search(PB.pos, t)
        fp = [d for d in bwd if d not in psd]
        rows.append({"phrase": ph, "terms": len(t), "biword hits": len(bwd), "positional hits": len(psd), "false positives": len(fp),
                     "biword precision": (len(bwd) - len(fp)) / len(bwd) if bwd else 1.0, "positional precision": 1.0})
    pdf = store("phrase", pd.DataFrame(rows)); show(pdf.round(3))
    if len(pdf):
        tot_b, tot_fp = int(pdf["biword hits"].sum()), int(pdf["false positives"].sum())
        st.success(f"**Inference:** over {len(pdf)} phrases the biword index returned {tot_b} documents, of which {tot_fp} were false positives "
                   f"(micro-precision {(tot_b - tot_fp) / max(1, tot_b):.2f}); the positional index returned only true phrase matches (precision 1.0). "
                   f"The positional index costs more space ({sum(len(p) for v in PB.pos.values() for p in v.values())} position entries vs {sum(len(v) for v in PB.bi.values())} biword postings) "
                   "but verifies adjacency, supports phrases of any length and proximity queries (e.g. NEAR/k); the biword index is faster but approximate for 3+ term phrases.")

# =================================================================== D : BST vs B-Tree
with tabs[4]:
    st.subheader("Dictionary search: Binary Search Tree vs B-Tree")
    d1, d2, d3, d4 = st.columns(4)
    order = d1.selectbox("Insertion order", ["first appearance in corpus", "alphabetical (sorted)", "random"])
    t_deg = d2.slider("B-Tree minimum degree t", 2, 16, 4, help="each node holds t-1 … 2t-1 keys")
    reps = d3.select_slider("Repetitions per query", [100, 500, 1000, 2000, 5000], 1000)
    n_rand = d4.slider("Extra random vocabulary queries", 0, 30, 10)

    first_seen = list(dict.fromkeys(t for d in DOCS for t in B.tokens[d.id]))
    items = [(t, B.inv[t]) for t in first_seen]
    if order.startswith("alpha"): items.sort()
    elif order == "random": random.Random(3).shuffle(items)
    bst, tb = ir.build_dictionary("bst", items); bt, tbt = ir.build_dictionary("btree", items, t_deg)
    vocab = list(B.inv)
    avg_cmp = lambda s: sum(s.search(t)[1] for t in vocab) / len(vocab)
    st.markdown("**Structure statistics** (dictionary of all index terms)")
    show(pd.DataFrame([
        {"structure": "Binary Search Tree", "terms": bst.size, "height": bst.height(), "nodes": bst.node_count(), "avg comparisons / lookup": round(avg_cmp(bst), 2), "build time (ms)": round(tb * 1e3, 2)},
        {"structure": f"B-Tree (t={t_deg})", "terms": bt.size, "height": bt.height(), "nodes": bt.node_count(), "avg comparisons / lookup": round(avg_cmp(bt), 2), "build time (ms)": round(tbt * 1e3, 2)}]))
    default_q = "retrieval\ninverted index\nsearch engine ranking\nstemming lemmatization\nneural networks training\nclimate change emissions\nzzzunknown\npostings list compression\nquery optimization indexes\nencryption keys"
    qtxt = st.text_area("Queries (one per line) – each is preprocessed and looked up term by term", default_q, height=150)
    qs = {l.strip(): B.q(l) for l in qtxt.splitlines() if l.strip()}
    rnd = random.Random(11)
    for t in rnd.sample(vocab, min(n_rand, len(vocab))): qs[f"[random term] {t}"] = [t]
    if st.button("▶ Run dictionary experiment", type="primary") or R("dict") is not None:
        if st.session_state.get("_dict_run") != (CKEY, order, t_deg, reps, n_rand, qtxt) or R("dict") is None:
            with st.spinner("Benchmarking …"):
                bq = ir.benchmark_queries(bst, bt, B.ranker, qs, reps)
            store("dict", {"queries": bq, "order": order, "t": t_deg, "height": (bst.height(), bt.height()),
                           "avg_cmp": (avg_cmp(bst), avg_cmp(bt)), "build": (tb, tbt)})
            st.session_state["_dict_run"] = (CKEY, order, t_deg, reps, n_rand, qtxt)
        bq = R("dict")["queries"]
        st.markdown("**Experimental results** (times are averages in microseconds over the repetitions; *search* = dictionary lookup only; *retrieval* = lookup + postings fetch + TF-IDF scoring + top-10 sort)")
        show(bq.round(2))
        st.bar_chart(bq.set_index("query")[["BST search (µs)", "B-Tree search (µs)"]])
        st.bar_chart(bq.set_index("query")[["BST retrieval (µs)", "B-Tree retrieval (µs)"]])
        m = bq.mean(numeric_only=True)
        s_w = "B-Tree" if m["B-Tree search (µs)"] < m["BST search (µs)"] else "BST"
        r_w = "B-Tree" if m["B-Tree retrieval (µs)"] < m["BST retrieval (µs)"] else "BST"
        c_w = "B-Tree" if m["B-Tree comparisons"] < m["BST comparisons"] else "BST"
        st.success(f"**Inference (this run):** mean search time BST {m['BST search (µs)']:.2f} µs vs B-Tree {m['B-Tree search (µs)']:.2f} µs → **{s_w}** faster; "
                   f"mean retrieval time BST {m['BST retrieval (µs)']:.1f} µs vs B-Tree {m['B-Tree retrieval (µs)']:.1f} µs → **{r_w}** faster; "
                   f"key comparisons per query BST {m['BST comparisons']:.1f} vs B-Tree {m['B-Tree comparisons']:.1f} → **{c_w}** needs fewer. "
                   f"(Insertion order: {order}; heights BST {bst.height()} vs B-Tree {bt.height()}.) Retrieval time is dominated by postings scoring, which is identical for both dictionaries, so the dictionary choice matters mostly for the lookup part.")
    st.markdown("### Scaling experiment (synthetic vocabularies)")
    sizes = st.multiselect("Vocabulary sizes", [1000, 2000, 5000, 10000, 20000], [1000, 5000, 10000])
    if st.button("▶ Run scaling experiment") and sizes:
        with st.spinner("Building trees …"):
            sc_df = pd.concat([ir.scaling_experiment(sizes, "random", t_deg), ir.scaling_experiment(sizes, "sorted", t_deg)], ignore_index=True)
        store("scaling", sc_df)
    if R("scaling") is not None:
        show(R("scaling").round(2))
        st.caption("Alphabetical (sorted) insertion degenerates an unbalanced BST into a linked list (height ≈ n), while the B-Tree stays balanced (height ≈ log_t n).")

# =================================================================== E : tolerant retrieval
with tabs[5]:
    st.subheader("Tolerant retrieval: wildcard, spelling correction, k-gram index, edit distance, phonetic (Soundex)")
    kk = st.radio("k for the k-gram index", [2, 3], horizontal=True, key="kg")
    SURF, SC, PERM, KG = get_corrector(CKEY, kk, DOCS)
    st.caption(f"Tolerant dictionary = surface vocabulary (lowercase, hyphens split, no stemming): {len(SURF.inv)} terms · {len(KG.idx)} distinct {kk}-grams")

    st.markdown("### 1 · Wildcard queries")
    wcol1, wcol2 = st.columns([2, 1])
    pat = wcol1.text_input("Wildcard pattern (* = any string, ? = one character)", "retriev*")
    p_res = PERM.wildcard(pat); k_res, k_cand = KG.wildcard(pat)
    t0 = time.perf_counter(); [PERM.wildcard(pat) for _ in range(200)]; tp = (time.perf_counter() - t0) / 200 * 1e6
    t0 = time.perf_counter(); [KG.wildcard(pat) for _ in range(200)]; tk = (time.perf_counter() - t0) / 200 * 1e6
    wcol2.metric("Permuterm matches", "n/a (? used)" if p_res is None else len(p_res)); wcol2.metric(f"{kk}-gram matches (after filter)", len(k_res))
    st.write("**Expansions:** " + (", ".join(sorted(k_res)) or "none"))
    st.caption(f"{kk}-gram candidates before regex post-filter: {len(k_cand)} · permuterm {tp:.1f} µs · k-gram {tk:.1f} µs per query")
    if k_res:
        dset = sorted({d for t in k_res for d in SURF.inv[t]})
        show(pd.DataFrame([{"doc": DN[d], "matching terms": ", ".join(t for t in sorted(k_res) if d in SURF.inv[t])} for d in dset]))
    wl = ["retriev*", "*tion", "co*ing", "s?arch", "*ing", "net*k", "pre*", "*ranking*", "dat?", "ind*x"]
    rows = []
    for w in wl:
        pr = PERM.wildcard(w); kr, kc = KG.wildcard(w)
        rows.append({"pattern": w, "permuterm results": None if pr is None else len(pr), "k-gram candidates": len(kc), "k-gram results": len(kr),
                     "agree": "—" if pr is None else ("yes" if pr == kr else "no (multi-* / boundary)")})
    st.markdown("**Wildcard experiment**"); wdf = store("wildcard", pd.DataFrame(rows).astype({"permuterm results": "Int64"})); show(wdf)

    st.markdown("### 2 · Spelling correction (edit distance, k-gram + edit distance, Soundex)")
    sc1, sc2, sc3 = st.columns([3, 2, 1])
    bad = sc1.text_input("Query with misspellings", "retreival of documnts using invertd indx")
    meth = sc2.selectbox("Correction method", ["K-gram + edit distance", "Edit distance (brute force)", "Soundex (phonetic)"])
    maxd = sc3.slider("Max edit distance", 1, 3, 2)
    corrected, rows = [], []
    for w in ir.tokenize(bad):
        w = w.lower()
        if w in SURF.inv or w in ir.STOPWORDS: corrected.append(w); rows.append({"query word": w, "in dictionary": True, "suggestions": "—", "chosen": w}); continue
        t0 = time.perf_counter()
        if meth.startswith("K-gram"): sug, nc = SC.kgram(w, maxd); extra = f"{nc} candidates"
        elif meth.startswith("Edit"): sug = SC.brute(w, maxd); extra = f"{len(SC.vocab)} compared"
        else: sug = SC.phonetic(w); extra = f"soundex {ir.soundex(w)}"
        dt = (time.perf_counter() - t0) * 1e3
        ch = sug[0][0] if sug else w; corrected.append(ch)
        rows.append({"query word": w, "in dictionary": False, "suggestions": ", ".join(f"{t} ({d})" for t, d in sug[:4]) or "none", "chosen": ch, "work": extra, "ms": round(dt, 2)})
    show(pd.DataFrame(rows))
    cq = " ".join(corrected); st.markdown(f"**Corrected query:** `{cq}`")
    o1, o2 = st.columns(2)
    for col, label, q in ((o1, "Without correction", bad), (o2, "With correction", cq)):
        res = B.ranker.tfidf(B.q(q), 5); col.markdown(f"**{label}** — processed `{B.q(q)}`")
        show(pd.DataFrame([{"doc": DN[d], "score": round(s, 3)} for d, s in res]) if res else pd.DataFrame({"result": ["no matching documents"]}), target=col)

    st.markdown("### 3 · Experiment: how tolerant is the system?")
    e1, e2 = st.columns(2)
    n_typo = e1.slider("Number of synthetic typos (sub / del / ins / transposition)", 50, 300, 150, 50)
    if st.button("▶ Run tolerance experiment", type="primary"):
        with st.spinner("Generating typos and correcting …"):
            store("tolerant", run_tolerance(SC, SURF, B, QUERIES, n_typo))
    T = R("tolerant")
    if T:
        show(T["spelling"].round(3)); st.bar_chart(T["spelling"].set_index("method")[["top-1 accuracy", "top-3 accuracy"]])
        st.caption(f"{T['n']} typos · the k-gram index narrows the search to {T['avg_cand']:.0f} candidates on average (vs {len(SC.vocab)} for brute force).")
        if T["e2e"]:
            ee = T["e2e"]
            st.markdown("**End-to-end retrieval quality with one typo per judged query** (MAP, mean of 3 random seeds)")
            show(pd.DataFrame([{"clean query": ee["clean"], "query with typo": ee["typo"], "typo + k-gram correction": ee["corrected"]}]).round(3))
            st.success(f"**Inference:** one typo cuts MAP from {ee['clean']:.3f} to {ee['typo']:.3f}; k-gram + edit-distance correction recovers it to {ee['corrected']:.3f} "
                       f"({(ee['corrected'] - ee['typo']) / max(1e-9, ee['clean'] - ee['typo']) * 100:.0f}% of the loss).")
        st.caption("Sample typos: " + "; ".join(f"{m} (← {w}, {k})" for w, m, k in T["examples"]))

# =================================================================== G : inferences
with tabs[6]:
    st.subheader("Inference & discussion (auto-generated from the experiments you ran)")
    if st.button("▶ Run all experiments with default settings", type="primary"):
        with st.spinner("Running all experiments …"):
            if QUERIES:
                steps_ = [ir.PrepConfig(False, "keep", False, "none"), ir.PrepConfig(True, "keep", False, "none"), ir.PrepConfig(True, "split", False, "none"),
                          ir.PrepConfig(True, "split", True, "none"), ir.PrepConfig(True, "split", True, "stem"), ir.PrepConfig(True, "split", True, "lemma")]
                names_ = ["raw", "+lowercase", "+hyphen split", "+stop-words", "+stemming", "+lemmatization"]
                rr = []
                for n_, c_ in zip(names_, steps_):
                    s_, _ = ir.evaluate(get_bundle(CKEY, c_, DOCS), QUERIES, "tfidf", 5); rr.append({"pipeline": n_, "vocabulary": s_["vocab_size"], "MAP": s_["MAP"], "nDCG@5": s_["nDCG@5"]})
                store("ablation", pd.DataFrame(rr))
                res_ = {}
                for nm_ in ("none", "stem", "lemma"):
                    s_, _ = ir.evaluate(get_bundle(CKEY, ir.PrepConfig(True, "split", True, nm_), DOCS), QUERIES, "tfidf", 5); res_[nm_] = s_
                store("stemlemma", {"table": pd.DataFrame(res_).T.reset_index(), "k": 5})
            PB_ = get_bundle(CKEY, ir.PrepConfig(True, "split", False, "none"), DOCS)
            ph_ = ["search engine optimization", "machine learning models", "information retrieval system", "inverted index", "search engine", "deep learning models", "binary search trees", "state-of-the-art representations", "web search engine", "query optimization step"]
            rows_ = []
            for ph in ph_:
                t = PB_.q(ph); b_ = ir.biword_search(PB_.bi, t); p_ = ir.positional_search(PB_.pos, t)
                rows_.append({"phrase": ph, "biword hits": len(b_), "positional hits": len(p_), "false positives": len([d for d in b_ if d not in p_])})
            store("phrase", pd.DataFrame(rows_))
            fs = list(dict.fromkeys(t for d in DOCS for t in B.tokens[d.id])); its = [(t, B.inv[t]) for t in fs]
            b1, _ = ir.build_dictionary("bst", its); b2, _ = ir.build_dictionary("btree", its, 4)
            qd = {q: B.q(q) for q in ["retrieval", "inverted index", "search engine ranking", "neural networks training", "climate change emissions", "zzzunknown"]}
            store("dict", {"queries": ir.benchmark_queries(b1, b2, B.ranker, qd, 1000), "order": "first appearance", "t": 4})
            store("scaling", pd.concat([ir.scaling_experiment([1000, 5000, 10000], "random", 4), ir.scaling_experiment([1000, 5000, 10000], "sorted", 4)], ignore_index=True))
            store("tolerant", run_tolerance(SC, SURF, B, QUERIES, 150))
        st.rerun()

    st.markdown("#### 1 · Which preprocessing technique improved retrieval quality?")
    a = R("ablation")
    if a is not None:
        g = a["MAP"].diff().fillna(0); i = g.iloc[1:].idxmax()
        st.write(f"MAP rises from **{a['MAP'].iloc[0]:.3f}** (raw tokens) to **{a['MAP'].max():.3f}** with the best pipeline. The biggest single jump is **{a['pipeline'].iloc[i]}** (ΔMAP {g.iloc[i]:+.3f}). "
                 "Lowercasing fixes sentence-initial capitals; stop-word removal stops very common words from diluting scores; normalization (stemming/lemmatization) bridges inflected query/document forms.")
    else: st.info("Run the ablation in tab B1 (or press the button above).")
    st.markdown("#### 2 · Stemming or lemmatization?")
    s = R("stemlemma")
    if s is not None:
        t = s["table"]; k = s["k"]
        row = lambda m: t[t.iloc[:, 0].astype(str).str.contains(m, case=False)].iloc[0]
        rs, rl = row("stem"), row("lemma")
        st.write(f"Stemming: MAP {rs['MAP']:.3f}, vocabulary {int(rs['vocab_size'])}. Lemmatization: MAP {rl['MAP']:.3f}, vocabulary {int(rl['vocab_size'])}. "
                 f"**{'Stemming' if rs['MAP'] >= rl['MAP'] else 'Lemmatization'}** performed better on this collection (see tab B2 for per-query results and the justification).")
    else: st.info("Open tab B2 (or press the button above).")
    st.markdown("#### 3 · Which phrase index was more accurate?")
    p = R("phrase")
    if p is not None and len(p):
        st.write(f"Across {len(p)} test phrases the biword index produced **{int(p['false positives'].sum())} false positives** out of {int(p['biword hits'].sum())} hits; the positional index produced none. "
                 "→ The **positional index** is more accurate (exact adjacency check, any phrase length); the biword index is exact only for 2-term phrases.")
    else: st.info("Open tab C (or press the button above).")
    st.markdown("#### 4 · Which tree structure was faster?")
    dres = R("dict")
    if dres is not None:
        m = dres["queries"].mean(numeric_only=True)
        st.write(f"Average search time: BST {m['BST search (µs)']:.2f} µs vs B-Tree {m['B-Tree search (µs)']:.2f} µs; average comparisons: {m['BST comparisons']:.1f} vs {m['B-Tree comparisons']:.1f}.")
        sc_ = R("scaling")
        if sc_ is not None:
            big = sc_[sc_["vocab size"] == sc_["vocab size"].max()]
            for _, r in big.iterrows():
                st.write(f"At {int(r['vocab size'])} terms with {r['insertion order']} insertion: BST height {int(r['BST height'])}, B-Tree height {int(r['B-Tree height'])}; "
                         f"{r['BST avg comparisons']:.1f} vs {r['B-Tree avg comparisons']:.1f} comparisons, {r['BST avg search (µs)']:.2f} vs {r['B-Tree avg search (µs)']:.2f} µs per lookup.")
        st.write("Interpretation: with a small, randomly-ordered vocabulary a plain BST is competitive in pure Python (few levels, simple nodes). The B-Tree gives a guaranteed O(log n) height regardless of insertion order and needs far fewer node visits, which is what matters on disk or with sorted input where the BST degenerates.")
    else: st.info("Run the experiment in tab D (or press the button above).")
    st.markdown("#### 5 · How tolerant was the retrieval model?")
    tt = R("tolerant")
    if tt is not None:
        sp = tt["spelling"].set_index("method")
        st.write("Top-1 / top-3 accuracy: " + "; ".join(f"**{m}** {r['top-1 accuracy']:.0%} / {r['top-3 accuracy']:.0%}" for m, r in sp.iterrows()) +
                 f" on {tt['n']} synthetic typos. Wildcards are resolved exactly by permuterm and k-gram indexes (see tab E).")
        if tt.get("e2e"): st.write(f"End-to-end MAP: clean {tt['e2e']['clean']:.3f} → typo {tt['e2e']['typo']:.3f} → corrected {tt['e2e']['corrected']:.3f}.")
    else: st.info("Run the experiment in tab E (or press the button above).")
    st.markdown("#### 6 · Limitations")
    st.markdown("""- Small, synthetic, English-only collection (50 short documents) → differences between methods are small and may not generalise; relevance judgments were made by one assessor.
- Whole files are single documents (no passage retrieval); PDF/Excel extraction is text-only (no OCR, tables are flattened).
- Porter stemmer / WordNet lemmatizer are English-specific; the lemmatizer uses a POS-guessing heuristic instead of a real POS tagger.
- No semantic matching (synonyms, embeddings): queries must share words (or word stems) with the documents.
- The in-memory Python trees measure interpreter overhead as much as algorithmic cost; B-Tree benefits (disk-page locality) are not visible in RAM.
- Spelling correction is context-free (no language model), so real-word errors (e.g. *form* vs *from*) are not detected.""")
    st.markdown("#### 7 · How can the system be improved?")
    st.markdown("""- Use a larger standard test collection (e.g. CACM, Cranfield, TREC) and several assessors; report significance tests.
- Add query expansion / pseudo-relevance feedback, synonyms (WordNet) and dense retrieval with embeddings (hybrid with BM25).
- Use a POS tagger before lemmatization, language detection and multilingual analyzers.
- Compress the index (gamma / variable-byte codes), skip pointers, and a disk-based B+-tree dictionary.
- Context-aware spelling correction (noisy channel model with bigram language model) and query-log based suggestions.
- OCR for scanned PDFs, passage-level indexing and result snippets with highlighting.""")
