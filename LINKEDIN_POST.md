I built a small experiment to see whether hybrid search really beats vector search for RAG.

It did: it ranked the right document first for 26 of 30 questions, against 20. But my first version barely won, with 21.

The theory makes sense. Embeddings understand meaning but can struggle with product codes, error codes and exact names. Keyword search (BM25) is great at those, but misses paraphrases. Combine them and you should get the best of both.

So I tested it:

🔹 A fake company knowledge base of 160 short documents, with dozens of near-identical blenders, errors and projects that differ mainly by code
🔹 30 labelled questions: 10 with little more than a code, 10 reworded with no code, and 10 normal questions that contain a code
🔹 Three retrievers compared: vector (MiniLM), BM25, and an equal-weight hybrid using Reciprocal Rank Fusion (RRF)

How often each one ranked the right document first:
• Hybrid: 26 of 30
• BM25: 24 of 30
• Vector: 20 of 30

Vector got every reworded question right but mixed up similar codes. BM25 got every code right but missed most reworded questions. Hybrid wasn't the best at either, but it was good at both.

What surprised me was why that first version did so badly.

For "How do I authenticate?", vector search ranked the right document 1st, but hybrid put it 17th.

The reason: the only word BM25 matched was "how", in an unrelated document. Everything else tied on zero, and RRF treated that arbitrary order as a real vote.

Two small fixes took hybrid from 21 to 26:
1. Ignore filler words like "how" and "my"
2. Drop documents with no matching words before combining

The dataset is small and made up, and I designed it around similar codes. So my takeaway isn't "always use hybrid". It's: look at what your users actually search for, then measure.

Code, dataset and results are on GitHub 👇
[GitHub link]

Has hybrid search helped or hurt in your RAG system?

#RAG #GenAI #AIEngineering #LLM #VectorSearch #LangChain #InformationRetrieval
