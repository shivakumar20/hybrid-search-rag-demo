"""
make_data.py - Build the data set: many documents that differ mainly by code.

Starts from the 22 documents in data/base_documents.json and adds blenders, errors and projects whose
descriptions are nearly identical. The codes asked about are picked at random
(fixed seed), not chosen by looking at search results.

    uv run make_data.py      # writes data/documents.json and data/queries.json
"""

# json writes the data files, random makes the random choices.
import json
import random
from pathlib import Path

# The base documents are read from here, and the results are written here too.
DATA_DIR = Path(__file__).parent / "data"
# A fixed seed (42) gives the same "random" choices on every run, so anyone
# can recreate exactly this data.
rng = random.Random(42)

# Start with the 22 base documents.
docs = json.loads((DATA_DIR / "base_documents.json").read_text(encoding="utf-8"))
# Remembers which document belongs to which code.
ids = {}  # code -> document id


# Adds one new document to the list.
def add(code, title, text):
    # Number the new documents: hard-001, hard-002, ... (:03d pads with zeros).
    doc_id = f"hard-{len(ids) + 1:03d}"
    ids[code] = doc_id
    docs.append({"id": doc_id, "title": title, "text": text})


# --- 58 blenders with look-alike codes (7742X and 7724X already exist) -------
# Combine 10 similar numbers with 6 letters to get 60 codes.
skus = [f"SKU-{n}{s}" for n in (7742, 7724, 7472, 7427, 7247, 7274, 7744, 7722, 7422, 7442)
        for s in "XYZKVW"]
# Remove the two codes that the base documents already use.
skus = [c for c in skus if c not in ("SKU-7742X", "SKU-7724X")]
# Every blender gets the same sentence, with a few randomly chosen specs.
# This is what makes them hard to tell apart.
for c in skus:
    add(c, f"{c} commercial blender specifications",
        f"{c} is a {rng.choice(['1.8', '2.0', '2.2', '2.4'])} kW commercial blender with a "
        f"{rng.choice([2, 3, 4, 5])}-litre BPA-free jar, {rng.choice([6, 8, 10, 12])} speed "
        f"settings and a pulse mode. Warranty: {rng.choice([1, 2, 3])} years on the motor.")

# --- 40 error codes ----------------------------------------------------------
# ERR-5010 to ERR-5049 (range stops before its last number).
errors = [f"ERR-{n}" for n in range(5010, 5050)]
for c in errors:
    add(c, f"Error {c}",
        f"{c} is raised by the {rng.choice(['billing', 'orders', 'search', 'login', 'reporting'])} "
        f"service when a request fails. Retry after {rng.choice([10, 20, 30, 60])} seconds. If it "
        f"continues, escalate to the {rng.choice(['platform', 'backend', 'data', 'security'])} team.")

# --- 40 projects -------------------------------------------------------------
# PRJ-1043 to PRJ-1082. PRJ-1042 is already in the base documents.
projects = [f"PRJ-{n}" for n in range(1043, 1083)]
for c in projects:
    add(c, f"Project {c} status",
        f"{c} is led by {rng.choice(['Asha', 'Ravi', 'Meera', 'Daniel', 'Fatima'])} with a budget of "
        f"{rng.choice([10, 20, 30, 40])} lakh rupees. Phase 1 is complete; phase 2 is planned to go "
        f"live in {rng.choice(['March', 'April', 'May', 'June', 'July'])}.")

# Now the questions. Each one stores its text, the right document and its type.
queries = []


# Puts a random code into each question template. {} is where the code goes.
def ask(kind, templates, codes):
    # sample() picks different codes, and zip() pairs each with a template.
    for template, code in zip(templates, rng.sample(codes, len(templates))):
        queries.append({"query": template.format(code), "relevant": ids[code], "type": kind})


# 10 code-only questions
ask("keyword", ["{} specifications"] * 4, skus)
ask("keyword", ["{}"] * 3, errors)
ask("keyword", ["{} status"] * 3, projects)

# 10 paraphrases: no code, answered by the base documents
for q, rel in [
    ("How do I authenticate?", "kb-01"),
    ("How do I get paid back for a work trip?", "kb-16"),
    ("Am I allowed to do my job remotely on Fridays?", "kb-17"),
    ("How much holiday time off am I entitled to?", "kb-18"),
    ("My computer is broken, can I get a new one?", "kb-19"),
    ("How long do we keep old server records?", "kb-22"),
    ("Can someone who uses a wheelchair get into the building?", "kb-11"),
    ("Do I have to take a course on privacy rules every year?", "kb-12"),
    ("What paperwork does a new supplier have to hand in?", "kb-14"),
    ("How quickly are accounts finalised after a month finishes?", "kb-15"),
]:
    queries.append({"query": q, "relevant": rel, "type": "semantic"})

# 10 natural questions that also contain a code
ask("mixed", ["What is the jar size of {}?", "How much liquid fits in the {}?",
              "How powerful is the {}?", "How long is the {} motor covered for?"], skus)
ask("mixed", ["How long should I wait before trying again after {}?",
              "Who should I contact about {}?", "Which service causes {}?"], errors)
ask("mixed", ["Who is in charge of {}?", "When will {} be finished?",
              "How much money does {} have?"], projects)

# Write both lists as JSON files.
for name, data in (("documents", docs), ("queries", queries)):
    (DATA_DIR / f"{name}.json").write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print(f"Wrote {len(docs)} documents and {len(queries)} questions to {DATA_DIR}")
