"""
langchain_version.py - The same hybrid search in "3 lines" with LangChain.

This is the production-style version from the diagrams: a vector retriever you
already have + a BM25Retriever + an EnsembleRetriever that fuses them with RRF.

Tested with langchain 1.x, where EnsembleRetriever lives in `langchain_classic`.
(On older langchain 0.x the import is `from langchain.retrievers import EnsembleRetriever`.)

    uv run langchain_version.py "SKU-7742X specifications"
"""

import sys
import warnings

# langchain-community announces that it is being retired. It still works, so
# hide the notice to keep the output readable.
warnings.filterwarnings("ignore", message=".*langchain-community.*")

from hybrid_search import keywords, load_documents  # first: it quiets Hugging Face

# EnsembleRetriever combines searches, BM25Retriever is the keyword search,
# FAISS stores vectors, and HuggingFaceEmbeddings creates them.
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


# Our own version of BM25Retriever. It inherits everything and changes one step.
class KeywordRetriever(BM25Retriever):
    """BM25Retriever always returns k documents, even ones that match nothing.
    This version drops documents that share no keywords with the question."""

    # LangChain calls this method for every question.
    def _get_relevant_documents(self, query, *, run_manager):
        # First, let the normal BM25Retriever do its search.
        found = super()._get_relevant_documents(query, run_manager=run_manager)
        # The question's key words, as a set, so they are easy to compare.
        wanted = set(keywords(query))
        # "&" gives the words both sets share. No shared words means an empty set,
        # which counts as False, so that document is dropped.
        return [d for d in found if wanted & set(keywords(d.page_content))]


print("Loading the model (the first run downloads about 90 MB)...")

# Convert our documents to LangChain's format. page_content is searched;
# metadata is extra information we want back with each result.
docs = [
    Document(page_content=f"{d['title']}. {d['text']}", metadata={"id": d["id"], "title": d["title"]})
    for d in load_documents()
]

# 0. The vector retriever you probably already have in your RAG project
# The same model as in hybrid_search.py. FAISS stores the document vectors,
# and k=3 asks for the 3 closest ones.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_retriever = FAISS.from_documents(docs, embeddings).as_retriever(search_kwargs={"k": 3})

# 1. Keyword retriever - ONE line
# preprocess_func=keywords applies our filler-word fix here too.
bm25_retriever = KeywordRetriever.from_documents(docs, k=3, preprocess_func=keywords)

# 2-3. Fuse both with Reciprocal Rank Fusion - TWO lines
# The weights say how much each search counts: here, equally.
hybrid_retriever = EnsembleRetriever(retrievers=[vector_retriever, bm25_retriever],
                                     weights=[0.5, 0.5])

# Use the question typed in the terminal, or this example if there is none.
query = " ".join(sys.argv[1:]) or "SKU-7742X specifications"
print(f'\nQUESTION: "{query}"')
# Ask all three the same question and print their top 3 titles.
for name, retriever in [("VECTOR - searches by meaning", vector_retriever),
                        ("KEYWORD (BM25) - searches by exact words", bm25_retriever),
                        ("HYBRID - combines both", hybrid_retriever)]:
    print(f"\n  {name}")
    # invoke() runs the search. [:3] is needed because hybrid can return up to 6.
    results = retriever.invoke(query)[:3]
    if not results:
        print("     (no document contains the key words)")
    for i, doc in enumerate(results, start=1):
        print(f"     {i}. {doc.metadata['title']}")
