# Simple RAG (Retrieval-Augmented Generation) — from scratch

A minimal RAG pipeline built by hand to understand how RAG actually works.
No vector database, no framework (LangChain etc.), and **no API keys** — it
runs entirely on your own machine.

The point of this project isn't to be production-ready. It's to make every
stage of RAG visible and understandable, in as little code as possible.

## What it does

It stores a few short text passages, then answers questions by:
1. finding the passage most relevant to the question, and
2. handing that passage to a local LLM to write the answer.

Crucially, when the answer **isn't** in the stored passages, it says so
instead of making something up — which is the whole reason RAG exists.

## How it works — the five steps

RAG splits into a one-time **indexing** phase and a per-question
**query** phase.

**Indexing (done once):**
1. **Load** — read in some text.
2. **Chunk** — split it into small passages (here, one per paragraph).
3. **Embed** — turn each chunk into a vector (a list of 384 numbers that
   captures its meaning) using an embedding model.

**Query (runs for every question):**
4. **Retrieve (R)** — embed the question, then score it against every chunk
   using **cosine similarity**, and keep the closest ones.
5. **Augment + Generate (A + G)** — paste the retrieved chunk(s) into the
   prompt as context, then have a local LLM write the answer from that context.

## Stack

- **[sentence-transformers](https://www.sbert.net/)** (`all-MiniLM-L6-v2`) — embeddings
- **numpy** — cosine similarity math
- **[Ollama](https://ollama.com/)** (`llama3.2`) — local LLM for generation

Everything runs locally and offline once the models are downloaded.

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com/) installed.

```bash
# Python dependencies
pip install sentence-transformers ollama numpy

# Pull the local LLM (one-time download, ~2 GB)
ollama pull llama3.2
```

The embedding model (`all-MiniLM-L6-v2`, ~80 MB) downloads automatically the
first time you run the script.

## Run

```bash
python rag.py
```

You'll see the chunks, a demo of similarity scores, the retrieved chunk for a
sample question, and the final generated answer.

## Things I learned building this

- An **embedding** is just text turned into a list of numbers, where similar
  meanings produce similar numbers.
- **Cosine similarity** measures how close two vectors point — that single
  number is the entire engine of retrieval.
- Vector **shape** matters: `(384,)` (one vector) vs `(1, 384)` (a vector
  wrapped in a list) causes subtle, silent bugs downstream.
- LLMs **hallucinate** — they generate plausible text whether or not they
  actually know the answer. RAG fixes this by grounding the answer in
  retrieved facts, so the model can honestly say "I don't know."
- You don't need a vector database until you have enough chunks that the
  brute-force similarity loop gets slow.

## Possible next steps

- Tighter grounding via prompt tuning
- Smarter chunking (size-based, with overlap) for messier documents
- Reading real `.txt` / `.pdf` files instead of a hardcoded string
- Swapping the brute-force loop for a real vector database (Qdrant, Chroma)
  once the number of chunks grows
