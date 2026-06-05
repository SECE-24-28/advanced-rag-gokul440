# RAG (Retrieval-Augmented Generation) Demo

This repository contains a single script, `rag.py`, demonstrating a minimal **RAG (Retrieval-Augmented Generation)** pipeline using:

- **SentenceTransformers** to create embeddings
- **FAISS** as a vector index for similarity search
- **Hugging Face Transformers** to generate answers from retrieved context

## What the script does

1. Creates a small in-memory list of example documents.
2. Encodes documents into vectors using `SentenceTransformer('all-MiniLM-L6-v2')`.
3. Builds a **FAISS** index (`IndexFlatL2`) over the document embeddings.
4. Loads a text generation model (`distilgpt2`).
5. For a given query, it:
   - embeds the query
   - retrieves the top-`k` most similar documents from FAISS
   - builds a prompt combining **retrieved context + question**
   - generates an answer using the text-generation pipeline

## File overview

### `rag.py`
Contains:
- `documents`: example knowledge base
- embedding/index setup
- `simple_rag(query, k=1)`: retrieval + prompt augmentation + generation
- example usage with several sample queries

## Setup / Installation

Install the dependencies (you can adapt versions as needed):

```bash
pip install transformers sentence-transformers faiss-cpu torch
```

> Note: The original file was generated from a Colab notebook and includes a commented-out `pip install ...` block.

## Run

```bash
python rag.py
```

You should see:
- the number of documents
- FAISS index creation logs
- retrieved documents, augmented prompt, and generated answers for each sample query

## `simple_rag` API

```python
answer = simple_rag(query: str, k: int = 1) -> str
```

- `k`: number of retrieved documents to include as context
- Returns: generated text with the prompt removed

## Notes / Limitations

- This is a **toy/demo** implementation: documents are hard-coded, and retrieval uses a single fixed FAISS index.
- `distilgpt2` is small and may not produce reliably factual answers for complex questions.
- For production RAG, you would typically:
  - use real document loading + chunking
  - persist the FAISS index
  - use a stronger instruction-tuned generator
  - implement better prompt formatting and answer constraints

