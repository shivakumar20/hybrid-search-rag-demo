"""
hybrid_search.py - Vector search + BM25 + Reciprocal Rank Fusion, from scratch.

Three retrievers over the same documents:
  1. vector_search  -> semantic meaning (sentence-transformers embeddings + cosine similarity)
  2. bm25_search    -> exact keyword matching (rank_bm25)
  3. hybrid_search  -> fuses both rankings with Reciprocal Rank Fusion (RRF)

Run a single query interactively:
    uv run hybrid_search.py "PRJ-1051 status"
"""

# Standard Python tools: json reads the data files, os sets environment
# variables, re splits text into words, sys reads what you type in the terminal.
import json
import os
import re
import sys
from pathlib import Path

# Keep the terminal output readable: hide Hugging Face progress bars and notices.
# These must be set before any Hugging Face library is imported.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

# BM25Okapi is the keyword search. ENGLISH_STOP_WORDS is a ready-made list of
# filler words ("how", "my", "is").
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# The "data" folder that sits next to this file.
DATA_DIR = Path(__file__).parent / "data"
# RRF gives a document 1 / (60 + rank) points. The 60 keeps the gap between
# 1st and 2nd place small, so one list cannot decide everything alone.
RRF_K = 60  # standard constant from the original RRF paper (Cormack et al., 2009)


def load_documents():
    # Read the JSON file and return it as a list of dictionaries,
    # each with an "id", a "title" and a "text".
    with open(DATA_DIR / "documents.json", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> list[str]:
    """Lowercase and split into word tokens.

    \\w+ keeps underscores, so 'E_CONN_REFUSED' stays ONE token, while
    'SKU-7742X' becomes ['sku', '7742x'] - the distinctive part '7742x' is
    still an exact, rare token that BM25 can match.
    """
    # lower() makes "SKU" and "sku" equal. \w+ means "a run of letters, digits
    # or underscores", so spaces and punctuation split the words.
    return re.findall(r"\w+", text.lower())


def keywords(text: str) -> list[str]:
    """Tokens without filler words such as 'how', 'my' and 'is'.

    Filler words appear in almost every document, so matching on them says
    nothing about the topic. The list is scikit-learn's standard English one.
    """
    # Split into words, then keep only those that are not filler words.
    # Example: "How do I authenticate?" becomes ["authenticate"].
    return [t for t in tokenize(text) if t not in ENGLISH_STOP_WORDS]


# Prepares the documents once, then answers as many questions as you like.
class HybridSearcher:
    # Runs once, when you write HybridSearcher(documents).
    def __init__(self, documents, model_name="all-MiniLM-L6-v2", embedder=None,
                 clean_keywords=True):
        # clean_keywords=False gives the original, unfixed keyword search, so
        # experiment.py can show the difference the fix makes.
        self.clean_keywords = clean_keywords
        # Choose how to split text: with the fix (keywords) or without it (tokenize).
        self.tokenize = keywords if clean_keywords else tokenize
        # Keep the documents, and their ids in the same order. Position 0 in every
        # list below always refers to the same document.
        self.docs = documents
        self.ids = [d["id"] for d in documents]
        # Join title and text, so both can be searched.
        corpus = [f"{d['title']}. {d['text']}" for d in documents]

        # --- Lexical index (BM25) -------------------------------------------
        # Split every document into words and let BM25 count them. Rare words
        # (like "7742x") will be worth more than common ones.
        self.bm25 = BM25Okapi([self.tokenize(t) for t in corpus])

        # --- Semantic index (embeddings) ------------------------------------
        # `embedder` is any function: list[str] -> 2-D numpy array of
        # L2-normalised vectors. By default we use sentence-transformers.
        if embedder is None:
            # Imported here because it is slow to load and only needed in this case.
            from sentence_transformers import SentenceTransformer

            # The model turns a text into 384 numbers that describe its meaning.
            # Texts with similar meaning get similar numbers.
            model = SentenceTransformer(model_name)
            # A small function: texts in, vectors out. Normalising makes every vector
            # length 1, which keeps the comparison in vector_search simple.
            embedder = lambda texts: model.encode(texts, normalize_embeddings=True)
        self.embed = embedder
        # Turn all documents into vectors now, so each question is fast later.
        self.doc_vectors = self.embed(corpus)

    # Each search returns a ranking: list of (doc_id, score), best first.

    # SEARCH 1: by meaning.
    def vector_search(self, query):
        # Turn the question into a vector. embed() expects a list, so we pass a
        # list with one question and take the first result with [0].
        q = self.embed([query])[0]
        # Compare the question with every document at once (@ multiplies matrices).
        # A higher score means a closer meaning.
        scores = self.doc_vectors @ q  # cosine similarity (vectors are normalised)
        # argsort() gives positions from lowest to highest score; [::-1] reverses
        # that, so the best document comes first.
        order = scores.argsort()[::-1]
        return [(self.ids[i], float(scores[i])) for i in order]

    # SEARCH 2: by exact words.
    def bm25_search(self, query):
        # One score per document: higher when it contains more of the question's
        # words, and when those words are rare.
        scores = self.bm25.get_scores(self.tokenize(query))
        # argsort() gives positions from lowest to highest score; [::-1] reverses
        # that, so the best document comes first.
        order = scores.argsort()[::-1]
        # Pair each document id with its score, best first.
        ranking = [(self.ids[i], float(scores[i])) for i in order]
        # THE FIX, part 2 (part 1 is ignoring filler words in keywords()).
        if self.clean_keywords:
            # A score of 0 means "no matching words". Those documents are all
            # tied, so their order is random and must not count as a ranking.
            ranking = [(doc_id, score) for doc_id, score in ranking if score > 0]
        return ranking

    # SEARCH 3: combine both.
    def hybrid_search(self, query, weights=(0.5, 0.5), k=RRF_K):
        """Reciprocal Rank Fusion.

        score(doc) = w_vec * 1/(k + rank_vec) + w_bm25 * 1/(k + rank_bm25)

        Only RANKS are used, never raw scores, so we never have to compare
        cosine similarities (0..1) with BM25 scores (0..20+). A document that
        is decent in BOTH lists beats one that is great in only one. A document
        missing from a list simply gets no points from it.
        """
        # How much each search counts. (0.5, 0.5) means equally.
        w_vec, w_bm25 = weights
        # Every document starts with 0 points.
        fused = {doc_id: 0.0 for doc_id in self.ids}
        # Go through the two result lists, one after the other.
        for weight, ranking in ((w_vec, self.vector_search(query)),
                                (w_bm25, self.bm25_search(query))):
            # rank is 1, 2, 3... The "_" is the raw score, which RRF ignores.
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                # Add points: 1st place gets weight/61, 2nd gets weight/62, and so on.
                # Documents found by both searches collect points twice.
                fused[doc_id] += weight * (1.0 / (k + rank))
        # Sort by points, highest first. x[1] is the points part of (id, points).
        ranking = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        # Leave out documents that no search gave points to.
        return [(doc_id, score) for doc_id, score in ranking if score > 0]

    def title(self, doc_id):
        # Find the first document with this id and return its title.
        return next(d["title"] for d in self.docs if d["id"] == doc_id)


# Prints the top 3 results of each search for one question.
def show(searcher, query, top_k=3):
    print(f'\nQUESTION: "{query}"')
    # Run all three searches and print them one below the other.
    for name, results in [
        ("VECTOR - searches by meaning", searcher.vector_search(query)),
        ("KEYWORD (BM25) - searches by exact words", searcher.bm25_search(query)),
        ("HYBRID - combines both", searcher.hybrid_search(query)),
    ]:
        print(f"\n  {name}")
        if not results:
            print("     (no document contains the key words)")
        # results[:top_k] keeps only the first 3.
        for rank, (doc_id, _) in enumerate(results[:top_k], start=1):
            print(f"     {rank}. {searcher.title(doc_id)}")


# This part runs only when you start this file directly, not when another
# file imports it.
if __name__ == "__main__":
    print("Loading the model (the first run downloads about 90 MB)...")
    # Load the documents and prepare both searches.
    searcher = HybridSearcher(load_documents())
    # sys.argv[1:] is what you typed after the file name. If you typed nothing,
    # use these two example questions.
    queries = sys.argv[1:] or [
        "PRJ-1051 status",          # a code: vector search mixes up similar projects
        "How do I authenticate?",   # reworded: keyword search finds nothing
    ]
    for q in queries:
        show(searcher, q)
    print('\nTry your own:  uv run hybrid_search.py "your question here"')
