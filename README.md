# Barakah Bakers Policy Q&A — RAG from Scratch (Project 2)

A grounded, citation-backed Question-Answering system built completely from scratch (no LangChain, LlamaIndex, or external RAG frameworks) over Barakah Bakers' Markdown policy documents and a real-world PDF allergen guide (`Allergen_guide_for_cake_makers.pdf`). It retrieves the most relevant chunks, answers strictly from those sources with exact citations, and refuses with `"I don't know"` when the documents do not support an answer.

## Credits & Program
- **Author:** Laraib Huma (`Laraib-code23`)
- **Program:** Agentic AI (Cohort 37), Institute of Emerging Careers (IEC)
- **Trainer:** Sir Talha Khan
- **Facilitator / Collaborator:** Tanzeel Ahmad
- **Repository:** https://github.com/Laraib-code23/rag-from-scratch-p2

## Demo Video
- **Walkthrough (cited answers + refusal):** [Watch Demo Video](https://www.loom.com/share/d83bfeb6f53e487ba4a76a820bc166d8)

## Problem
Standard LLM chatbots hallucinate bakery policies (refund windows, deposit rules, allergen safety) when they guess instead of reading official documents. This project solves that by building a transparent, measurable RAG pipeline that:
1. Ingests and cleans both Markdown (`.md`) and messy real-world PDF (`.pdf`) documents.
2. Grounds every answer in retrieved chunks with exact `source_file` and `chunk_id` citations.
3. Explicitly responds `"I don't know"` when the answer is not supported by the corpus.
4. Measures retrieval quality reproducibly using a committed `golden.json` test set (`eval.py`) and estimates token cost per answer (`cost.py`).

## Architecture Diagram
docs/ (.md + Allergen_guide_for_cake_makers.pdf)
        |
        v
[1. Ingestion & Cleanup]  -- rag.py (pypdf + regex hyphen/header/footer cleanup)
        |
        v
[2. Custom Chunker]       -- chunk_size=800 chars, overlap=150 chars (40 chunks)
        |
        v
[3. Embeddings & Cache]   -- all-MiniLM-L6-v2 -> cache/vectors.npz + chunks.json
        |
        v
[4. Retrieval (k = 5)]    -- v0: NumPy cosine similarity
        |                    v1: hybrid.py (BM25 + Vector via RRF)
        v
[5. Grounded Generation]  -- Gemini 3.1 Flash-Lite + Pydantic RagAnswer schema
        |                    (strict citations or "I don't know" refusal)
        v
CLI (rag.py) / Eval (eval.py) / Cost (cost.py)

## Evaluation Results (k = 5, 40 Chunks, 20 Golden Questions)
Evaluated using `eval.py` against `golden.json` (17 answerable questions across `direct`, `paraphrase`, `exact_term`, and `multi_part` types, plus 3 `must_refuse` questions).

| Run | Retriever | Recall@5 | Missed Question(s) | Refusal Top Score Range (Q18-Q20) |
|-----|-----------|----------|--------------------|-----------------------------------|
| v0 | Vector cosine (`all-MiniLM-L6-v2` + NumPy) | 16/17 = 0.94 | Q8 (`paraphrase`: melted cake report window) | 0.513 - 0.544 |
| v1 | Hybrid (Vector + BM25 + RRF) | 15/17 = 0.88 | Q8 (`paraphrase`), Q11 (`paraphrase`: phone number sharing) | 0.031 - 0.033 |

### Key Takeaways
- Vector vs. Hybrid after PDF ingestion: On the 40-chunk corpus (`Allergen_guide_for_cake_makers.pdf` included), v0 (16/17 = 0.94) beat v1 (15/17 = 0.88) at Recall@5.
- Why Q8 and Q11 missed in v1: Both are `paraphrase` questions with low exact lexical overlap against policy text, and extra PDF chunks competed inside the top-5 RRF window.
- Score scale difference: v0 produces cosine similarity scores (0-1), whereas v1 produces RRF scores (1 / (k + rank)), so refusal relies on strict groundedness enforcement rather than a single raw score cutoff.
- Safe refusal: Out-of-scope questions (Q18-Q20) return `"I don't know"` with `citations: []`.

## Cost per Answer
Measured over the first 10 questions in `golden.json` using `cost.py` with `gemini-3.1-flash-lite`.

| Metric | Value |
|--------|-------|
| Average input tokens / answer | 1120.0 |
| Average output tokens / answer | 84.0 |
| Estimated cost / answer (USD) | $0.000146 USD |

## Sample Verified Outputs
Grounded PDF Citation — `python rag.py "What allergens must be declared on cakes?" --no-log`
{
  "answer": "The food law focuses on 14 main food types that must be declared as allergens: celery/celeriac, cereals containing gluten, crustaceans, eggs, fish, lupin, milk, molluscs, mustard, nuts, peanuts, sesame seeds, soya, and sulphur dioxide.",
  "citations": [
    {
      "source_file": "Allergen_guide_for_cake_makers.pdf",
      "chunk_id": "Allergen_guide_for_cake_makers.pdf#1"
    }
  ]
}

Out-of-Scope Refusal — `python rag.py "Who is the owner of Barakah Bakers?" --no-log`
{
  "answer": "I don't know",
  "citations": []
}

## Key Design Decisions
- Chunk size (800 chars) & overlap (150 chars): Keeps individual policy rules intact within a chunk while preserving boundary context across the 40-chunk corpus.
- Messy PDF handling: Extracts text via `pypdf` and normalizes broken hyphenation, line wraps, and repeating headers/footers before chunking.
- Retriever trade-off (v0 vs v1): Vector cosine (0.94) outperformed hybrid BM25 + RRF (0.88) on paraphrase-heavy queries after adding the PDF allergen guide.
- k = 5: Balances multi-part context (Q15-Q17) against prompt size (1120.0 avg input tokens/answer).
- Zero RAG frameworks: Direct NumPy cosine search, custom `BM25Index` + RRF, and Pydantic schema validation keep the system transparent and reproducible.

## Repository Structure
.
|-- docs/               # Policy Markdown files (.md) + Allergen_guide_for_cake_makers.pdf
|-- rag.py              # Ingestion, PDF cleanup, chunker, cache, retrieval, CLI
|-- hybrid.py           # From-scratch BM25Index and RRF fusion (v1)
|-- eval.py             # Evaluation runner (Recall@5 across golden.json)
|-- cost.py             # Token usage and cost-per-answer calculator (10 questions)
|-- golden.json         # 20 evaluation questions (17 answerable + 3 must-refuse)
|-- main.py             # Entrypoint placeholder
|-- pyproject.toml      # Project configuration (no-package uv setup)
|-- uv.lock             # Locked dependencies
`-- .gitignore          # Excludes .env, .venv/, cache/, __pycache__/

## Setup & Reproduction (Fresh Machine)
git clone https://github.com/Laraib-code23/rag-from-scratch-p2.git
cd rag-from-scratch-p2

uv venv
.venv\Scripts\activate
uv sync

# Create .env (do not commit):
GEMINI_API_KEY=your_gemini_api_key_here

python rag.py "What allergens must be declared on cakes?" --rebuild --no-log
python rag.py "Who is the owner of Barakah Bakers?" --no-log
python eval.py --golden golden.json -k 5 --mode v0
python eval.py --golden golden.json -k 5 --mode v1
python cost.py
