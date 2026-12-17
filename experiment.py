"""
experiment.py - Which search finds the right document: vector, keyword or hybrid?

We ask 30 questions about 160 documents, many with look-alike codes. For each
one we already know the right document, so we can check where each search
ranked it.

    uv run experiment.py              # simple results
    uv run experiment.py --details    # adds Recall@3, MRR and the weight sweep

Also saved:
  - results/per_query.csv, results/summary.csv
  - results/hybrid_results.png
"""

# csv writes the result tables, json reads the questions, sys reads the
# --details option from the terminal.
import csv
import json
import sys
from pathlib import Path

# Reuse the search code from hybrid_search.py.
from hybrid_search import DATA_DIR, HybridSearcher, load_documents

# Where the chart and tables are saved.
RESULTS_DIR = Path(__file__).parent / "results"
# The names used in the data, and the friendlier names shown on screen.
METHODS = ["Vector", "BM25", "Hybrid"]
LABELS = {"Vector": "Vector", "BM25": "Keyword", "Hybrid": "Hybrid"}


def rank_of(ranking, doc_id):
    """Position of the right document, or None if the search did not find it."""
    # Walk down the results, counting from 1, and stop at the right document.
    # If we never meet it, return None.
    return next((i for i, (d, _) in enumerate(ranking, start=1) if d == doc_id), None)


# Turns a list of ranks, such as [1, 1, 3, None], into three scores from 0 to 1.
def metrics(ranks):
    n = len(ranks)
    return {
        # Share of questions with the right document in 1st place.
        "Hit@1": sum(r == 1 for r in ranks) / n,
        # Share of questions with the right document in the top 3.
        "Recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
        # 1st place earns 1, 2nd earns 1/2, 3rd earns 1/3, not found earns 0.
        # MRR is the average.
        "MRR": sum(1 / r for r in ranks if r is not None) / n,
    }


# Asks every question with all three searches and notes the right document's rank.
def run(searcher, queries, weights=(0.5, 0.5)):
    rows = []
    for q in queries:
        # One row per question: the question, the right answer, and three ranks.
        rows.append({
            "query": q["query"],
            "type": q["type"],
            "relevant": q["relevant"],
            "Vector": rank_of(searcher.vector_search(q["query"]), q["relevant"]),
            "BM25": rank_of(searcher.bm25_search(q["query"]), q["relevant"]),
            "Hybrid": rank_of(searcher.hybrid_search(q["query"], weights), q["relevant"]),
        })
    return rows


# Scores for one type of question, or for all of them if query_type is None.
def summarise(rows, query_type=None):
    subset = [r for r in rows if query_type in (None, r["type"])]
    return {m: metrics([r[m] for r in subset]) for m in METHODS}


def first_place(rows, method):
    """How many questions had the right document in 1st place."""
    # True counts as 1, so this sum counts the first places.
    return sum(r[method] == 1 for r in rows)


# Turns 1 into "1st", 2 into "2nd", None into "not found".
def ordinal(rank):
    if rank is None:
        return "not found"
    # 11, 12 and 13 are special: "11th", not "11st".
    if 10 <= rank % 100 <= 20:
        return f"{rank}th"
    return f"{rank}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(rank % 10, 'th')}"


# Prints the easy-to-read result. `rows` uses the fix, `before` does not.
def print_simple(rows, before):
    n = len(rows)
    # Part 1: one line per question. In the f-strings, :<58 means "pad to 58
    # characters, left-aligned" and :>10 means "right-aligned".
    print("\n1. WHERE DID EACH SEARCH RANK THE RIGHT DOCUMENT?  (1st = perfect)\n")
    print(f"   {'Question':<58}{'Vector':>10}{'Keyword':>11}{'Hybrid':>10}")
    print("   " + "-" * 89)
    for r in rows:
        print(f"   {r['query']:<58}{ordinal(r['Vector']):>10}"
              f"{ordinal(r['BM25']):>11}{ordinal(r['Hybrid']):>10}")

    # Part 2: total score as a bar of # signs, best search first.
    print(f"\n2. SCORE: right document in 1st place, out of {n} questions\n")
    for m in sorted(METHODS, key=lambda m: -first_place(rows, m)):
        hits = first_place(rows, m)
        print(f"   {LABELS[m]:<9}{'#' * hits}{'.' * (n - hits)}  {hits} of {n}")

    # Part 3: the same score for each type of question. This shows where each
    # search is strong or weak.
    print("\n3. SCORE BY TYPE OF QUESTION\n")
    print(f"   {'':<31}{'Vector':>8}{'Keyword':>9}{'Hybrid':>8}")
    for qtype, label in [("keyword", "Code or name only"), ("semantic", "Reworded, no code"),
                         ("mixed", "Normal question with specifics")]:
        # Keep only this type, then count first places for each search.
        subset = [r for r in rows if r["type"] == qtype]
        v, b, h = (first_place(subset, m) for m in METHODS)
        print(f"   {label:<31}{v:>8}{b:>9}{h:>8}   (out of {len(subset)})")

    # Part 4: compare the results with and without the keyword fix.
    print("\n4. DID THE FIX HELP?  (ignore filler words and documents with no match)\n")
    print(f"   {'':<9}{'Before':>8}{'After':>8}")
    for m in METHODS:
        print(f"   {LABELS[m]:<9}{first_place(before, m):>8}{first_place(rows, m):>8}")

    # Find the highest score, and every search that reached it (there may be a tie).
    best = max(first_place(rows, m) for m in METHODS)
    winners = [LABELS[m] for m in METHODS if first_place(rows, m) == best]
    print(f"\nBEST ON THIS DATA: {' and '.join(winners)} ({best} of {n})")


# Extra numbers, shown only with --details.
def print_details(searcher, queries, rows):
    for qtype in [None, "keyword", "semantic", "mixed"]:
        s = summarise(rows, qtype)
        label = "ALL QUERIES" if qtype is None else f"{qtype.upper()} QUERIES"
        print(f"\n{label}")
        print(f"  {'Method':<8}{'Hit@1':>8}{'Recall@3':>10}{'MRR':>8}")
        for m in METHODS:
            v = s[m]
            print(f"  {LABELS[m]:<8}{v['Hit@1']:>8.2f}{v['Recall@3']:>10.2f}{v['MRR']:>8.3f}")

    # Try different balances: 0.0 is keyword only, 1.0 is vector only.
    print("\nWEIGHT SWEEP  (vector weight / keyword weight -> hybrid MRR)")
    for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        ranks = [r["Hybrid"] for r in run(searcher, queries, weights=(w, 1 - w))]
        mrr = metrics(ranks)["MRR"]
        print(f"  {w:.1f} / {1 - w:.1f}   MRR={mrr:.3f}  {'#' * round(mrr * 40)}")


# Writes the results to two CSV files, which open in Excel.
def save(rows, before):
    RESULTS_DIR.mkdir(exist_ok=True)
    # File 1: one line per question.
    with open(RESULTS_DIR / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query", "type", "relevant", *METHODS, "BM25 before fix", "Hybrid before fix"])
        for r, b in zip(rows, before):
            ranks = [r[m] for m in METHODS] + [b["BM25"], b["Hybrid"]]
            w.writerow([r["query"], r["type"], r["relevant"]]
                       + ["not found" if x is None else x for x in ranks])
    # File 2: average scores per search and question type.
    with open(RESULTS_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["version", "query_type", "method", "Hit@1", "Recall@3", "MRR"])
        for version, data in [("after fix", rows), ("before fix", before)]:
            for qtype in ["all", "keyword", "semantic", "mixed"]:
                s = summarise(data, None if qtype == "all" else qtype)
                for m in METHODS:
                    w.writerow([version, qtype, m]
                               + [round(s[m][k], 3) for k in ("Hit@1", "Recall@3", "MRR")])


# Draws the bar chart and saves it as a picture.
def plot(rows):
    try:
        import matplotlib
        # "Agg" draws straight to a file, without opening a window.
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed - skipping chart)")
        return

    n = len(rows)
    names = {"Vector": "Vector\n(meaning)", "BM25": "Keyword\n(exact words)",
             "Hybrid": "Hybrid\n(both)"}
    order = sorted(METHODS, key=lambda m: first_place(rows, m))  # best ends up on top
    # The length of each bar.
    hits = [first_place(rows, m) for m in order]

    # Create the picture and draw one horizontal bar per search.
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.barh([names[m] for m in order], hits, height=0.5, color="#257de0")
    # Write "26 of 30" next to each bar.
    for y, h in enumerate(hits):
        ax.text(h + n * 0.014, y, f"{h} of {n}", va="center", fontsize=11, color="#191919")
    # Styling: leave room for the labels and remove lines we do not need.
    ax.set_xlim(0, n * 1.14)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelsize=11, labelcolor="#191919")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    fig.suptitle(f"How often was the right document ranked first? ({n} questions)",
                 x=0.02, ha="left", fontsize=13, color="#191919")
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / "hybrid_results.png")
    plt.close(fig)


# Runs the whole experiment from start to finish.
def main(details=False):
    with open(DATA_DIR / "queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    print("Loading the model (the first run downloads about 90 MB)...")
    docs = load_documents()
    # One searcher with the fix, one without. The second reuses the already
    # loaded model, so it does not load twice.
    searcher = HybridSearcher(docs)
    unfixed = HybridSearcher(docs, embedder=searcher.embed, clean_keywords=False)

    # Ask all questions with both versions, then print, save and draw.
    rows = run(searcher, queries)
    before = run(unfixed, queries)
    print_simple(rows, before)
    if details:
        print_details(searcher, queries, rows)
    save(rows, before)
    plot(rows)
    print(f"\nChart and CSV files saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    # Check whether --details was typed in the terminal.
    main(details="--details" in sys.argv[1:])
