"""
ir_core.py - Information Retrieval engine used by app.py (Streamlit front end).

Contains: document readers, preprocessing pipeline, inverted / positional / biword indexes,
TF-IDF + BM25 ranking, evaluation metrics, BST and B-Tree dictionaries, and tolerant-retrieval
structures (permuterm, k-gram, edit distance, Soundex).
"""
import io, math, re, time, bisect, random, string
from dataclasses import dataclass
from collections import defaultdict, Counter
from functools import lru_cache

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------
# NLTK resources (graceful fallbacks so the app still starts if the lab has no internet)
# ----------------------------------------------------------------------------------------------
import nltk
from nltk.stem import PorterStemmer

def _ensure(pkg, path):
    try:
        nltk.data.find(path); return True
    except LookupError:
        try:
            return bool(nltk.download(pkg, quiet=True))
        except Exception:
            return False

HAVE_WORDNET = _ensure("wordnet", "corpora/wordnet") and _ensure("omw-1.4", "corpora/omw-1.4")
HAVE_STOP = _ensure("stopwords", "corpora/stopwords")

_FALLBACK_STOP = set("""a about above after again against all am an and any are as at be because been before being below between both but by
can did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is
it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where
which while who whom why will with you your yours yourself yourselves also can could may might must shall would""".split())
try:
    from nltk.corpus import stopwords as _sw
    STOPWORDS = set(_sw.words("english")) | {"also"} if HAVE_STOP else _FALLBACK_STOP
except Exception:
    STOPWORDS = _FALLBACK_STOP

if HAVE_WORDNET:
    from nltk.stem import WordNetLemmatizer
    _lem = WordNetLemmatizer()
    try:
        _lem.lemmatize("tests", "n")
    except Exception:
        HAVE_WORDNET = False
_stem = PorterStemmer()

# ----------------------------------------------------------------------------------------------
# 1. Document loading
# ----------------------------------------------------------------------------------------------
@dataclass
class Doc:
    id: int
    name: str
    ext: str
    text: str
    size: int

SUPPORTED = ["txt", "md", "pdf", "docx", "xlsx", "xls", "csv"]

def read_file(name: str, data: bytes) -> str:
    ext = name.rsplit(".", 1)[-1].lower()
    if ext in ("txt", "md"):
        return data.decode("utf-8", errors="ignore")
    if ext == "pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in r.pages)
    if ext == "docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" ".join(c.text for c in row.cells))
        return "\n".join(parts)
    if ext in ("xlsx", "xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str)
        return "\n".join(" ".join(df.fillna("").astype(str).values.ravel()) for df in sheets.values())
    if ext == "csv":
        df = pd.read_csv(io.BytesIO(data), dtype=str)
        return " ".join(df.fillna("").astype(str).values.ravel())
    raise ValueError(f"Unsupported file type: {ext}")

def load_docs(files):  # files: list of (name, bytes)
    docs = []
    for name, data in files:
        try:
            text = read_file(name, data)
        except Exception as e:
            text = ""
        docs.append(Doc(len(docs), name, name.rsplit(".", 1)[-1].lower(), text, len(data)))
    return docs

# ----------------------------------------------------------------------------------------------
# 2. Preprocessing pipeline
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PrepConfig:
    lowercase: bool = True
    hyphen: str = "split"        # 'split' | 'merge' | 'keep'
    stopwords: bool = True
    norm: str = "none"           # 'none' | 'stem' | 'lemma'

    def label(self):
        return f"lower={self.lowercase}, hyphen={self.hyphen}, stop={self.stopwords}, norm={self.norm}"

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[\-\u2010\u2011][A-Za-z0-9]+)*(?:['\u2019][A-Za-z]+)?")

def tokenize(text):
    """Step 1 - tokenization: alphanumeric runs; hyphenated compounds stay together at this stage."""
    return _TOKEN_RE.findall(text)

def handle_hyphens(tokens, mode):
    out = []
    for t in tokens:
        if "-" in t or "\u2010" in t or "\u2011" in t:
            parts = re.split(r"[\-\u2010\u2011]", t)
            if mode == "split":   out.extend(p for p in parts if p)
            elif mode == "merge": out.append("".join(parts))
            else:                 out.append(t)
        else:
            out.append(t)
    return out

def strip_apostrophes(tokens):
    res = []
    for t in tokens:
        t = re.sub(r"['\u2019]s$", "", t)
        t = t.replace("'", "").replace("\u2019", "")
        if t: res.append(t)
    return res

@lru_cache(maxsize=200000)
def stem_word(w): return _stem.stem(w)

@lru_cache(maxsize=200000)
def lemma_word(w):
    if not HAVE_WORDNET or w.isdigit():
        return w
    lw = w.lower()
    for pos in ("v", "n", "a"):
        r = _lem.lemmatize(lw, pos)
        if r != lw:
            return r
    return w

def normalize(tokens, mode):
    if mode == "stem":  return [stem_word(t.lower()) for t in tokens]
    if mode == "lemma": return [lemma_word(t) for t in tokens]
    return tokens

def preprocess(text, cfg: PrepConfig):
    toks = strip_apostrophes(tokenize(text))
    if cfg.lowercase: toks = [t.lower() for t in toks]
    toks = handle_hyphens(toks, cfg.hyphen)
    if cfg.stopwords: toks = [t for t in toks if t.lower() not in STOPWORDS]
    return normalize(toks, cfg.norm)

def preprocess_trace(text, cfg: PrepConfig):
    """Returns every intermediate stage (for the front-end 'effect of each step' display)."""
    stages = {}
    toks = strip_apostrophes(tokenize(text)); stages["1. Tokenization"] = list(toks)
    if cfg.lowercase: toks = [t.lower() for t in toks]
    stages["2. Lowercasing" + ("" if cfg.lowercase else " (OFF)")] = list(toks)
    toks = handle_hyphens(toks, cfg.hyphen); stages[f"3. Hyphen handling ({cfg.hyphen})"] = list(toks)
    if cfg.stopwords: toks = [t for t in toks if t.lower() not in STOPWORDS]
    stages["4. Stop-word removal" + ("" if cfg.stopwords else " (OFF)")] = list(toks)
    toks = normalize(toks, cfg.norm)
    stages[{"none": "5. No normalization", "stem": "5. Stemming (Porter)", "lemma": "5. Lemmatization (WordNet)"}[cfg.norm]] = list(toks)
    return stages

# ----------------------------------------------------------------------------------------------
# 3. Indexes: inverted, positional, biword
# ----------------------------------------------------------------------------------------------
def build_inverted(tokens_by_doc):
    """term -> {doc_id: tf}"""
    inv = defaultdict(dict)
    for d, toks in tokens_by_doc.items():
        for t, c in Counter(toks).items():
            inv[t][d] = c
    return dict(sorted(inv.items()))

def build_positional(tokens_by_doc):
    """term -> {doc_id: [positions]}"""
    pos = defaultdict(lambda: defaultdict(list))
    for d, toks in tokens_by_doc.items():
        for i, t in enumerate(toks):
            pos[t][d].append(i)
    return {t: dict(v) for t, v in sorted(pos.items())}

def build_biword(tokens_by_doc):
    """'t1 t2' -> sorted list of doc ids"""
    bw = defaultdict(set)
    for d, toks in tokens_by_doc.items():
        for a, b in zip(toks, toks[1:]):
            bw[f"{a} {b}"].add(d)
    return {k: sorted(v) for k, v in sorted(bw.items())}

def biword_search(biword, terms):
    if len(terms) < 2: return None
    sets = [set(biword.get(f"{a} {b}", [])) for a, b in zip(terms, terms[1:])]
    res = set.intersection(*sets) if sets else set()
    return sorted(res)

def positional_search(positional, terms):
    """returns {doc: [start positions]} of exact phrase occurrences"""
    if not terms or any(t not in positional for t in terms): return {}
    docs = set(positional[terms[0]])
    for t in terms[1:]: docs &= set(positional[t])
    res = {}
    for d in sorted(docs):
        starts = []
        for p in positional[terms[0]][d]:
            if all((p + k) in set(positional[terms[k]][d]) for k in range(1, len(terms))):
                starts.append(p)
        if starts: res[d] = starts
    return res

def explain_false_positive(positional, terms, d):
    """Where do the individual bi-words occur in doc d? (shows why biword accepted a non-phrase)"""
    rows = []
    for a, b in zip(terms, terms[1:]):
        pa = positional.get(a, {}).get(d, []); pb = set(positional.get(b, {}).get(d, []))
        rows.append((f"{a} {b}", [p for p in pa if (p + 1) in pb]))
    return rows

# ----------------------------------------------------------------------------------------------
# 4. Ranking and evaluation
# ----------------------------------------------------------------------------------------------
class Ranker:
    def __init__(self, tokens_by_doc, inv):
        self.inv = inv
        self.N = len(tokens_by_doc)
        self.dl = {d: len(t) for d, t in tokens_by_doc.items()}
        self.avgdl = (sum(self.dl.values()) / max(1, self.N)) or 1.0
        self.df = {t: len(p) for t, p in inv.items()}
        sq = defaultdict(float)
        for t, p in inv.items():
            idf = self.idf(t)
            for d, tf in p.items():
                sq[d] += ((1 + math.log10(tf)) * idf) ** 2
        self.norm = {d: math.sqrt(v) or 1.0 for d, v in sq.items()}

    def idf(self, t):
        return math.log10(self.N / self.df[t]) if t in self.df else 0.0

    def tfidf(self, q_terms, k=10):
        sc = defaultdict(float); qc = Counter(q_terms)
        for t, qtf in qc.items():
            if t not in self.inv: continue
            wq = (1 + math.log10(qtf)) * self.idf(t)
            for d, tf in self.inv[t].items():
                sc[d] += wq * (1 + math.log10(tf)) * self.idf(t) / self.norm.get(d, 1.0)
        return sorted(((d, s) for d, s in sc.items() if s > 0), key=lambda x: (-x[1], x[0]))[:k]

    def bm25(self, q_terms, k=10, k1=1.5, b=0.75):
        sc = defaultdict(float)
        for t in set(q_terms):
            if t not in self.inv: continue
            n = self.df[t]; idf = math.log(1 + (self.N - n + 0.5) / (n + 0.5))
            for d, tf in self.inv[t].items():
                sc[d] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[d] / self.avgdl))
        return sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:k]

    def boolean(self, q_terms, op="AND"):
        sets = [set(self.inv.get(t, {})) for t in q_terms]
        if not sets: return []
        return sorted(set.intersection(*sets) if op == "AND" else set.union(*sets))

class Bundle:
    """Everything built for one (corpus, PrepConfig) pair."""
    def __init__(self, docs, cfg: PrepConfig):
        self.cfg = cfg
        self.docs = docs
        t0 = time.perf_counter()
        self.tokens = {d.id: preprocess(d.text, cfg) for d in docs}
        self.t_prep = time.perf_counter() - t0
        t0 = time.perf_counter(); self.inv = build_inverted(self.tokens); self.t_inv = time.perf_counter() - t0
        t0 = time.perf_counter(); self.pos = build_positional(self.tokens); self.t_pos = time.perf_counter() - t0
        t0 = time.perf_counter(); self.bi = build_biword(self.tokens); self.t_bi = time.perf_counter() - t0
        self.ranker = Ranker(self.tokens, self.inv)

    def q(self, text):
        return preprocess(text, self.cfg)

def precision_at(ranked, rel, k): 
    return sum(1 for d in ranked[:k] if d in rel) / k
def recall_at(ranked, rel, k):
    return sum(1 for d in ranked[:k] if d in rel) / max(1, len(rel))
def average_precision(ranked, rel):
    hits, s = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if d in rel: hits += 1; s += hits / i
    return s / max(1, len(rel))
def ndcg_at(ranked, rel, k):
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in rel)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(rel)) + 1))
    return dcg / idcg if idcg else 0.0
def reciprocal_rank(ranked, rel):
    for i, d in enumerate(ranked, 1):
        if d in rel: return 1 / i
    return 0.0

def evaluate(bundle: Bundle, queries: dict, model="tfidf", k=5, depth=20):
    """queries: {query_text: set(doc_id)} -> (summary dict, per-query DataFrame)"""
    rows = []
    for q, rel in queries.items():
        terms = bundle.q(q)
        res = bundle.ranker.tfidf(terms, depth) if model == "tfidf" else bundle.ranker.bm25(terms, depth)
        ranked = [d for d, _ in res]
        rows.append({"query": q, "relevant": len(rel), "retrieved": len(ranked),
                     f"P@{k}": precision_at(ranked, rel, k), f"R@{k}": recall_at(ranked, rel, k),
                     "AP": average_precision(ranked, rel), f"nDCG@{k}": ndcg_at(ranked, rel, k),
                     "RR": reciprocal_rank(ranked, rel)})
    df = pd.DataFrame(rows)
    summ = {"vocab_size": len(bundle.inv), "tokens": sum(len(t) for t in bundle.tokens.values()),
            f"P@{k}": df[f"P@{k}"].mean(), f"R@{k}": df[f"R@{k}"].mean(), "MAP": df["AP"].mean(),
            f"nDCG@{k}": df[f"nDCG@{k}"].mean(), "MRR": df["RR"].mean()}
    return summ, df

def conflation_report(docs, cfg):
    """Groups of surface words that collapse to the same index term under stem / lemma."""
    base = PrepConfig(cfg.lowercase, cfg.hyphen, cfg.stopwords, "none")
    surface = sorted({t for d in docs for t in preprocess(d.text, base)})
    out = {}
    for mode in ("stem", "lemma"):
        g = defaultdict(list)
        for w in surface:
            g[stem_word(w) if mode == "stem" else lemma_word(w)].append(w)
        out[mode] = {k: v for k, v in g.items() if len(v) > 1}
    return surface, out

# ----------------------------------------------------------------------------------------------
# 5. Dictionary structures: Binary Search Tree and B-Tree
# ----------------------------------------------------------------------------------------------
class _BSTNode:
    __slots__ = ("key", "val", "left", "right")
    def __init__(self, k, v): self.key, self.val, self.left, self.right = k, v, None, None

class BST:
    name = "Binary Search Tree"
    def __init__(self): self.root = None; self.size = 0
    def insert(self, k, v):
        if self.root is None: self.root = _BSTNode(k, v); self.size = 1; return
        cur = self.root
        while True:
            if k == cur.key: cur.val = v; return
            if k < cur.key:
                if cur.left is None: cur.left = _BSTNode(k, v); self.size += 1; return
                cur = cur.left
            else:
                if cur.right is None: cur.right = _BSTNode(k, v); self.size += 1; return
                cur = cur.right
    def search(self, k):
        """returns (value or None, #key comparisons)"""
        cur, c = self.root, 0
        while cur is not None:
            c += 1
            if k == cur.key: return cur.val, c
            cur = cur.left if k < cur.key else cur.right
        return None, c
    def height(self):
        h, level = 0, [self.root] if self.root else []
        while level:
            h += 1; level = [c for n in level for c in (n.left, n.right) if c]
        return h
    def node_count(self): return self.size

class _BNode:
    __slots__ = ("keys", "vals", "children", "leaf")
    def __init__(self, leaf=True): self.keys, self.vals, self.children, self.leaf = [], [], [], leaf

class BTree:
    """B-Tree of minimum degree t (every node except root has between t-1 and 2t-1 keys)."""
    name = "B-Tree"
    def __init__(self, t=3): self.t = t; self.root = _BNode(True); self.size = 0
    def _find(self, node, k):
        lo, hi, c = 0, len(node.keys), 0
        while lo < hi:
            mid = (lo + hi) // 2; c += 1
            if node.keys[mid] < k: lo = mid + 1
            else: hi = mid
        return lo, c
    def search(self, k):
        node, c = self.root, 0
        while True:
            i, cc = self._find(node, k); c += cc
            if i < len(node.keys):
                c += 1
                if node.keys[i] == k: return node.vals[i], c
            if node.leaf: return None, c
            node = node.children[i]
    def _split_child(self, parent, i):
        t = self.t; y = parent.children[i]; z = _BNode(y.leaf)
        mk, mv = y.keys[t - 1], y.vals[t - 1]
        z.keys, z.vals = y.keys[t:], y.vals[t:]
        y.keys, y.vals = y.keys[:t - 1], y.vals[:t - 1]
        if not y.leaf: z.children, y.children = y.children[t:], y.children[:t]
        parent.children.insert(i + 1, z); parent.keys.insert(i, mk); parent.vals.insert(i, mv)
    def insert(self, k, v):
        i, _ = self._find(self.root, k)
        # replace if exists
        node = self.root
        while True:
            i, _ = self._find(node, k)
            if i < len(node.keys) and node.keys[i] == k: node.vals[i] = v; return
            if node.leaf: break
            node = node.children[i]
        r = self.root
        if len(r.keys) == 2 * self.t - 1:
            s = _BNode(False); s.children = [r]; self.root = s
            self._split_child(s, 0); self._insert_nonfull(s, k, v)
        else:
            self._insert_nonfull(r, k, v)
        self.size += 1
    def _insert_nonfull(self, node, k, v):
        while True:
            i, _ = self._find(node, k)
            if node.leaf:
                node.keys.insert(i, k); node.vals.insert(i, v); return
            if len(node.children[i].keys) == 2 * self.t - 1:
                self._split_child(node, i)
                if k > node.keys[i]: i += 1
            node = node.children[i]
    def height(self):
        h, n = 1, self.root
        while not n.leaf: h += 1; n = n.children[0]
        return h
    def node_count(self):
        cnt, stack = 0, [self.root]
        while stack:
            n = stack.pop(); cnt += 1; stack.extend(n.children)
        return cnt

def build_dictionary(kind, items, t=3):
    """items: iterable of (term, postings) in desired insertion order"""
    s = BST() if kind == "bst" else BTree(t)
    t0 = time.perf_counter()
    for k, v in items: s.insert(k, v)
    return s, time.perf_counter() - t0

def retrieve_with_dict(dic, terms, ranker, k=10):
    """Full retrieval path: dictionary lookup -> postings fetch -> tf-idf accumulation -> top-k."""
    sc = defaultdict(float)
    for t in set(terms):
        postings, _ = dic.search(t)
        if not postings: continue
        idf = ranker.idf(t)
        for d, tf in postings.items():
            sc[d] += (1 + math.log10(tf)) * idf * idf / ranker.norm[d]
    return sorted(sc.items(), key=lambda x: -x[1])[:k]

def time_it(fn, repeats):
    t0 = time.perf_counter()
    for _ in range(repeats): fn()
    return (time.perf_counter() - t0) / repeats * 1e6   # microseconds

def benchmark_queries(bst, bt, ranker, queries_terms, repeats=2000):
    """queries_terms: {label: [terms]} -> DataFrame with comparisons, search time, retrieval time"""
    rows = []
    for label, terms in queries_terms.items():
        cb = sum(bst.search(t)[1] for t in terms); cbt = sum(bt.search(t)[1] for t in terms)
        sb = time_it(lambda: [bst.search(t) for t in terms], repeats)
        sbt = time_it(lambda: [bt.search(t) for t in terms], repeats)
        rb = time_it(lambda: retrieve_with_dict(bst, terms, ranker), max(1, repeats // 4))
        rbt = time_it(lambda: retrieve_with_dict(bt, terms, ranker), max(1, repeats // 4))
        rows.append({"query": label, "terms": len(terms),
                     "BST comparisons": cb, "B-Tree comparisons": cbt,
                     "BST search (µs)": sb, "B-Tree search (µs)": sbt,
                     "BST retrieval (µs)": rb, "B-Tree retrieval (µs)": rbt})
    return pd.DataFrame(rows)

def synthetic_vocab(n, seed=1):
    rnd = random.Random(seed); words = set()
    while len(words) < n:
        words.add("".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(4, 10))))
    return sorted(words)

def scaling_experiment(sizes, order="random", t=3, n_queries=500, repeats=3, seed=1):
    rows = []
    for n in sizes:
        vocab = synthetic_vocab(n, seed)
        ins = list(vocab)
        if order == "random": random.Random(seed).shuffle(ins)
        bst, tb = build_dictionary("bst", ((w, i) for i, w in enumerate(ins)))
        bt, tbt = build_dictionary("btree", ((w, i) for i, w in enumerate(ins)), t)
        qs = random.Random(seed + 1).sample(vocab, min(n_queries, n))
        sb = time_it(lambda: [bst.search(q) for q in qs], repeats) / len(qs)
        sbt = time_it(lambda: [bt.search(q) for q in qs], repeats) / len(qs)
        cb = sum(bst.search(q)[1] for q in qs) / len(qs); cbt = sum(bt.search(q)[1] for q in qs) / len(qs)
        rows.append({"vocab size": n, "insertion order": order, "BST height": bst.height(), "B-Tree height": bt.height(),
                     "BST avg comparisons": cb, "B-Tree avg comparisons": cbt,
                     "BST avg search (µs)": sb, "B-Tree avg search (µs)": sbt,
                     "BST build (ms)": tb * 1e3, "B-Tree build (ms)": tbt * 1e3})
    return pd.DataFrame(rows)

# ----------------------------------------------------------------------------------------------
# 6. Tolerant retrieval
# ----------------------------------------------------------------------------------------------
def edit_distance(a, b, transpositions=True):
    """Damerau-Levenshtein (optimal string alignment)."""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1): d[i][0] = i
    for j in range(lb + 1): d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if transpositions and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]

def kgrams(word, k=2):
    w = f"${word}$"
    return {w[i:i + k] for i in range(len(w) - k + 1)}

class KGramIndex:
    def __init__(self, vocab, k=2):
        self.k = k; self.idx = defaultdict(set)
        for t in vocab:
            for g in kgrams(t, k): self.idx[g].add(t)
    def wildcard(self, pattern):
        """Candidate terms from k-gram intersection, then post-filtered with a regex (as in the textbook)."""
        pieces = pattern.lower().split("*")
        grams = set()
        for i, p in enumerate(pieces):
            s = ("$" if i == 0 else "") + p + ("$" if i == len(pieces) - 1 else "")
            s = s.replace("?", "\x00")
            for j in range(len(s) - self.k + 1):
                g = s[j:j + self.k]
                if "\x00" not in g and g: grams.add(g)
        if not grams: return set(), set()
        sets = [self.idx.get(g, set()) for g in grams]
        cands = set.intersection(*sets)
        rx = re.compile("^" + re.escape(pattern.lower()).replace(r"\*", ".*").replace(r"\?", ".") + "$")
        return {c for c in cands if rx.match(c)}, cands
    def spelling_candidates(self, word, jaccard=0.2):
        qg = kgrams(word, self.k); counts = Counter()
        for g in qg:
            for t in self.idx.get(g, ()): counts[t] += 1
        res = []
        for t, c in counts.items():
            tg = len(kgrams(t, self.k)); j = c / (len(qg) + tg - c)
            if j >= jaccard: res.append((t, j))
        return res

class Permuterm:
    def __init__(self, vocab):
        rots = []
        for t in vocab:
            w = t + "$"
            for i in range(len(w)): rots.append((w[i:] + w[:i], t))
        rots.sort(); self.rots = rots; self.keys = [r for r, _ in rots]
    def wildcard(self, pattern):
        """Handles one '*' by rotating X*Y -> Y$X*. Extra '*' are post-filtered."""
        p = pattern.lower()
        if "?" in p: return None
        parts = p.split("*")
        if len(parts) == 1: key = p + "$"; exact = True
        else:
            x, y = parts[0], parts[-1]; key = y + "$" + x; exact = False
        lo = bisect.bisect_left(self.keys, key)
        hi = bisect.bisect_left(self.keys, key + "\uffff") if not exact else lo + 1
        cands = {self.rots[i][1] for i in range(lo, hi)} if not exact else {self.rots[i][1] for i in range(lo, hi) if self.rots[i][0] == key}
        if len(parts) > 2:
            rx = re.compile("^" + ".*".join(re.escape(x) for x in parts) + "$")
            cands = {c for c in cands if rx.match(c)}
        return cands

def soundex(word):
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word: return ""
    codes = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
             "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}
    first = word[0].upper(); prev = codes.get(word[0], ""); out = ""
    for ch in word[1:]:
        c = codes.get(ch, "")
        if c and c != prev: out += c
        if ch not in "hw": prev = c
    return (first + out + "000")[:4]

class SpellCorrector:
    def __init__(self, vocab, df, k=2):
        self.vocab = sorted(vocab); self.df = df; self.kg = KGramIndex(self.vocab, k)
        self.sx = defaultdict(list)
        for t in self.vocab: self.sx[soundex(t)].append(t)
    def _rank(self, word, cands, max_dist):
        r = [(t, edit_distance(word, t)) for t in cands]
        r = [(t, d) for t, d in r if d <= max_dist]
        return sorted(r, key=lambda x: (x[1], -self.df.get(x[0], 0), x[0]))
    def brute(self, word, max_dist=2):
        return self._rank(word, self.vocab, max_dist)
    def kgram(self, word, max_dist=2, jaccard=0.2):
        c = [t for t, _ in self.kg.spelling_candidates(word, jaccard)]
        return self._rank(word, c, max_dist), len(c)
    def phonetic(self, word, max_dist=99):
        c = self.sx.get(soundex(word), [])
        return self._rank(word, c, max_dist)

def perturb(word, rnd):
    kind = rnd.choice(["sub", "del", "ins", "swap"]); i = rnd.randrange(1, len(word) - 1)
    if kind == "sub":  return word[:i] + rnd.choice([c for c in string.ascii_lowercase if c != word[i]]) + word[i + 1:], kind
    if kind == "del":  return word[:i] + word[i + 1:], kind
    if kind == "ins":  return word[:i] + rnd.choice(string.ascii_lowercase) + word[i:], kind
    return word[:i] + word[i + 1] + word[i] + word[i + 2:], "swap"

def spelling_experiment(sc: SpellCorrector, n=150, seed=7, max_dist=2):
    rnd = random.Random(seed)
    pool = [t for t in sc.vocab if len(t) >= 5 and t.isalpha()]
    sample = rnd.sample(pool, min(n, len(pool)))
    cases = []
    for w in sample:
        m, kind = perturb(w, rnd)
        if m not in sc.df: cases.append((w, m, kind))   # skip if the typo is itself a valid term
    res = {"Edit distance (brute force)": [0, 0, 0.0], "K-gram + edit distance": [0, 0, 0.0], "Soundex (phonetic)": [0, 0, 0.0]}
    cand_cnt = []
    for w, m, _ in cases:
        for name, fn in (("Edit distance (brute force)", lambda x: sc.brute(x, max_dist)),
                         ("K-gram + edit distance", lambda x: sc.kgram(x, max_dist)[0]),
                         ("Soundex (phonetic)", lambda x: sc.phonetic(x))):
            t0 = time.perf_counter(); r = [t for t, _ in fn(m)]; dt = time.perf_counter() - t0
            res[name][2] += dt
            if r and r[0] == w: res[name][0] += 1
            if w in r[:3]: res[name][1] += 1
        cand_cnt.append(sc.kgram(m, max_dist)[1])
    N = max(1, len(cases))
    df = pd.DataFrame([{"method": k, "test typos": len(cases), "top-1 accuracy": v[0] / N, "top-3 accuracy": v[1] / N,
                        "avg time (ms)": v[2] / N * 1e3} for k, v in res.items()])
    return df, cases, (sum(cand_cnt) / max(1, len(cand_cnt)))
