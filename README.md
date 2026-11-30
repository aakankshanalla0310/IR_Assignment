# IR Assignment 1 – End-to-End Information Retrieval System (Streamlit)

Everything (upload → preprocessing → indexing → search → phrase queries → BST vs B-Tree → tolerant retrieval → inferences)
runs from the Streamlit front end.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit front end (7 tabs) |
| `ir_core.py` | IR engine: readers, preprocessing, inverted/positional/biword indexes, TF-IDF/BM25, metrics, BST, B-Tree, permuterm, k-gram, edit distance, Soundex |
| `dataset/` | 50 sample documents (20 txt, 10 pdf, 10 docx, 5 xlsx, 5 csv) |
| `ground_truth.json` | 24 test queries with relevant documents (used by the evaluation tabs; editable in the sidebar) |
| `build_dataset.py` | Script that generated `dataset/` and `ground_truth.json` (optional) |
| `requirements.txt` | Python dependencies |

## Install
```bash
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt
```
The first start downloads the NLTK data `wordnet`, `omw-1.4` and `stopwords` automatically (needs internet once).
If the machine is offline, run once on a connected machine: `python -c "import nltk; [nltk.download(x) for x in ('wordnet','omw-1.4','stopwords')]"`.
Without WordNet the app still runs (lemmatization is disabled with a warning) and a built-in stop-word list is used.

## Run
```bash
streamlit run app.py
```
Then open the URL shown in the terminal (default http://localhost:8501).

## Using the app
1. **Sidebar → Dataset:** upload the 50 files from `dataset/` (select all), or choose "Use bundled sample dataset".
2. **Sidebar → Preprocessing options:** lowercasing, hyphen handling (split / merge / keep), stop-word removal, none / stemming / lemmatization.
3. **A** search with TF-IDF, BM25 or Boolean AND/OR. **B1** stage-by-stage preprocessing, inverted index, ablation. **B2** stemming vs lemmatization.
   **C** biword vs positional phrase queries. **D** press *Run dictionary experiment* / *Run scaling experiment*. **E** wildcard / spelling correction; press *Run tolerance experiment*.
   **G** press *Run all experiments* for the auto-generated inferences.

Relevance judgments for your own dataset: paste `{"query": ["file1.pdf", "file2.txt"], ...}` in *Sidebar → Relevance judgments*.
